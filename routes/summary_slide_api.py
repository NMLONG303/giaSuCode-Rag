from fastapi import APIRouter
from pydantic import BaseModel
from config.logging_utils import log
from config.settings import BACKEND_URL
from retriever import retriever_manager, llm
import re, json, requests

router = APIRouter()

class GenerateRequest(BaseModel):
    doc_id: str

@router.post("/generate-summary-and-slides")
async def generate_summary_and_slides(req: GenerateRequest):
    """
    Sinh summary + slides (từ full document). Cải tiến:
    - Ép format xuất ra (ví dụ)
    - Nếu LLM không trả đủ slide → gọi lại + fallback auto-split
    - Gửi kết quả về Spring Boot
    """
    try:
        doc_id = req.doc_id
        log(f"⚙️ Bắt đầu generate-summary-and-slides cho doc_id='{doc_id}'")

        # 1) Lấy index (summary_index) từ retriever
        summary_index = retriever_manager.get_summary_index(doc_id)
        if not summary_index:
            raise Exception(f"Không tìm thấy summary_index cho doc_id={doc_id}")

        # 2) Sinh tóm tắt (~200-300 từ)
        log("📘 Tạo tóm tắt ngắn (~200-300 từ)...")
        summary_engine = summary_index.as_query_engine(similarity_top_k=5)
        summary_query = (
            "Hãy tóm tắt toàn bộ nội dung tài liệu dưới đây một cách súc tích, rõ ý, khoảng 200–300 từ. "
            "Trả về duy nhất một đoạn văn liền mạch (không danh sách)."
        )
        summary_resp = summary_engine.query(summary_query)
        summary_text = summary_resp.response.strip()
        log(f"✅ Sinh tóm tắt xong ({len(summary_text)} ký tự).")

        # 3) Lấy full_text (nội dung chi tiết) từ retriever
        log("📖 Lấy nội dung chi tiết toàn bộ tài liệu (similarity_top_k=10)...")
        full_engine = summary_index.as_query_engine(similarity_top_k=10)
        full_resp = full_engine.query(
            "Hãy tổng hợp toàn bộ nội dung chi tiết của tài liệu, giữ đầy đủ các ý chính và phụ."
        )
        full_text = full_resp.response.strip()
        log(f"✅ Lấy nội dung tài liệu xong ({len(full_text)} ký tự).")

        # 4) Prompt mạnh: ép định dạng, có ví dụ
        slide_prompt_template = f"""
Bạn là giảng viên tin học, hãy chia tài liệu sau thành 5–8 slide bài giảng có cấu trúc rõ ràng.

Yêu cầu:
- Mỗi slide gồm tiêu đề (~5 từ) và nội dung (~80–120 từ).
- Nội dung phải mang tính sư phạm: có ví dụ, giải thích, mở rộng.
- Nếu tài liệu ngắn, hãy tự diễn giải và mở rộng thêm để tạo đủ 5 slide.
- Không dùng định dạng markdown (** hoặc * hoặc #).

Định dạng bắt buộc:
Slide 1: <tiêu đề>
Nội dung: <đoạn 80–120 từ>

Slide 2: ...
...

Nội dung tài liệu:
---
{full_text}
---
"""

        log("🤖 Gửi prompt sinh slide lần 1...")
        slides_resp = llm.complete(slide_prompt_template)
        slides_raw = slides_resp.text.strip()
        log("=== RAW SLIDE OUTPUT (preview 2000 chars) ===")
        log(slides_raw[:2000])

        import re
        def parse_slides_from_raw(raw_text):
            blocks = re.split(r"(?=Slide\s*\d+\s*:)", raw_text, flags=re.IGNORECASE)
            parsed = []
            for block in blocks:
                m = re.search(r"Slide\s*\d+\s*:\s*(.+?)\n+Nội dung\s*[:\-]?\s*(.+)", block, re.S | re.IGNORECASE)
                if m:
                    title = m.group(1).strip()
                    content = re.sub(r"\s+", " ", m.group(2).strip())
                    parsed.append({"title": title, "content": content})
            return parsed

        slides = parse_slides_from_raw(slides_raw)
        log(f"🔎 Parse lần 1 được {len(slides)} slide.")

        # 5) Nếu chỉ có 0 hoặc 1 slide (chỉ intro) => cố gắng gọi LLM lần 2 với prompt yêu cầu MỞ RỘNG
        if len(slides) < 3:
            log("⚠️ Kết quả ít slide (<3). Thử gọi lại LLM với prompt mở rộng để ép tạo nhiều slide hơn...")
            expand_prompt = f"""
Đầu ra trước đó của bạn chỉ tạo ít slide. Hãy **MỞ RỘNG** thành **5 slide** rõ ràng theo format bắt buộc.
Dùng nội dung tài liệu sau để tách thành 5 slide độc lập (mỗi slide một ý chính):
---
{full_text}
---

Trả về đúng format:
Slide 1: <tiêu đề>
Nội dung: <3-8 câu>
...
Slide 5: <tiêu đề>
Nội dung: <3-8 câu>
            """
            slides_resp2 = llm.complete(expand_prompt)
            slides_raw2 = slides_resp2.text.strip()
            log("=== RAW SLIDE OUTPUT (retry preview 2000 chars) ===")
            log(slides_raw2[:2000])
            slides = parse_slides_from_raw(slides_raw2)
            log(f"🔎 Parse lần 2 được {len(slides)} slide.")

        # 6) Nếu vẫn không tạo đủ slide => fallback auto-split: chia full_text thành N chunk
        if len(slides) < 3:
            log("⚠️ LLM không trả đủ slide, dùng fallback auto-split từ full_text.")
            # đơn giản: chia theo đoạn / câu để tạo ít nhất 5 slide
            import math
            paragraphs = [p.strip() for p in re.split(r"\n{2,}", full_text) if p.strip()]
            if not paragraphs:
                # fallback theo câu
                sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', full_text) if s.strip()]
                chunk_count = min(5, max(1, len(sentences)//5 or 1))
                # group sentences into 5 chunks
                N = 5
                avg = max(1, math.ceil(len(sentences) / N))
                chunks = [" ".join(sentences[i:i+avg]) for i in range(0, len(sentences), avg)]
            else:
                N = min(6, max(3, len(paragraphs)))
                avg = max(1, math.ceil(len(paragraphs) / N))
                chunks = [" ".join(paragraphs[i:i+avg]) for i in range(0, len(paragraphs), avg)]

            slides = []
            for i, chunk in enumerate(chunks[:8]):
                slides.append({
                    "title": f"Phần {i+1}",
                    "content": (chunk[:1200] + "...") if len(chunk) > 1200 else chunk
                })
            log(f"🔧 Fallback tạo {len(slides)} slide từ full_text.")

        # 7) Thêm slide mở đầu (intro) nếu muốn, và set index
        doc_name = getattr(summary_index, "doc_name", f"Tài liệu {doc_id}")
        intro = {
            "title": f"Giới thiệu: {doc_name}",
            "content": f"Bài giảng trình bày nội dung chính của tài liệu {doc_name}."
        }
        # chèn intro làm slide đầu
        slides_with_intro = [intro] + slides
        # set index
        for i, s in enumerate(slides_with_intro):
            s["index"] = i + 1

        log(f"✅ Chuẩn bị tổng cộng {len(slides_with_intro)} slide (bao gồm intro).")

        # 8) Gửi summary + slides về Spring Boot
        try:
            summary_res = requests.post(
                f"{BACKEND_URL}/api/summaries",
                params={"documentId": doc_id},
                data=summary_text.encode("utf-8"),
                headers={"Content-Type": "text/plain"},
                timeout=20
            )
            log(f"📤 Gửi summary -> {summary_res.status_code}")
        except Exception as e:
            log(f"⚠️ Lỗi gửi summary: {e}")

        for slide in slides_with_intro:
            try:
                slide_res = requests.post(
                    f"{BACKEND_URL}/api/slides",
                    params={
                        "documentId": doc_id,
                        "index": slide["index"],
                        "title": slide["title"]
                    },
                    data=slide["content"].encode("utf-8"),
                    headers={"Content-Type": "text/plain"},
                    timeout=20
                )
                log(f"📤 Gửi slide {slide['index']} -> {slide_res.status_code}")
            except Exception as e:
                log(f"⚠️ Lỗi gửi slide {slide.get('index')}: {e}")

        result = {"summary": summary_text, "slides": slides_with_intro}
        log("🎯 Hoàn tất generate-summary-and-slides.")
        return result

    except Exception as e:
        log(f"❌ Lỗi generate_summary_and_slides: {e}")
        return {"error": str(e)}