from fastapi import APIRouter
from pydantic import BaseModel
from config.logging_utils import log
from config.settings import BACKEND_URL
from retriever import retriever_manager, llm
import re, json, requests

router = APIRouter()

class MindMapGenerateRequest(BaseModel):
    doc_id: str

@router.post("/generate-mindmap-nodes")
async def generate_mindmap_nodes(req: MindMapGenerateRequest):
    """
    Sinh cây mindmap từ tài liệu (doc_id).
    - Dùng summary_index để lấy nội dung tóm tắt và chi tiết.
    - LLM sinh JSON mô tả các node (title, description, children).
    - Gửi toàn bộ cây node về Spring Boot API /api/mindmap/import.
    """
    import os, json, re, requests
    from typing import Any

    try:
        doc_id = req.doc_id
        log(f" Bắt đầu generate-mindmap cho doc_id='{doc_id}'")

        # ===== 1. Lấy summary_index =====
        summary_index = retriever_manager.get_summary_index(doc_id)
        if not summary_index:
            raise Exception(f"Không tìm thấy summary_index cho doc_id={doc_id}")

        # ===== 2. Tổng hợp nội dung =====
        engine = summary_index.as_query_engine(similarity_top_k=10)
        full_resp = engine.query(
            "Hãy tổng hợp toàn bộ nội dung tài liệu theo cấu trúc rõ ràng, có các mục và tiểu mục."
        )
        full_text = full_resp.response.strip()

        # ===== 3. Prompt sinh JSON =====
        prompt = f"""
Bạn là trợ lý tạo mindmap học tập. 
Hãy đọc nội dung tài liệu dưới đây và TRẢ VỀ DUY NHẤT một JSON hợp lệ mô tả cây mindmap theo cấu trúc sau:

[
  {{
    "title": "Chủ đề chính",
    "description": "Mô tả ngắn",
    "children": [
      {{
        "title": "Ý chính 1",
        "description": "Giải thích",
        "children": [
          {{
            "title": "Ý phụ 1.1",
            "description": "..."
          }}
        ]
      }}
    ]
  }}
]

Yêu cầu:
- Trả về JSON hợp lệ 100%.
- KHÔNG thêm chữ, markdown (```json), hay mô tả ngoài JSON.

Nội dung tài liệu:
---
{full_text}
---
"""

        # ===== 4. Gọi LLM =====
        log(" Gọi LLM để sinh cấu trúc mindmap (JSON tree)...")
        llm_response = llm.complete(prompt)
        raw_output = llm_response.text.strip()

        log("=== RAW MINDMAP OUTPUT (preview 1000 chars) ===")
        log(raw_output[:1000])

        # ===== 5. Làm sạch JSON output =====
        def clean_json_output(raw: str) -> str:
            # Bỏ markdown và ký tự thừa
            cleaned = re.sub(r"^```(?:json)?", "", raw.strip(), flags=re.IGNORECASE | re.MULTILINE)
            cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE)
            # Tìm phần JSON chính (mở đầu bằng { hoặc [)
            match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
            return match.group(1).strip() if match else cleaned.strip()

        json_text = clean_json_output(raw_output)

        try:
            mindmap_data = json.loads(json_text)
        except json.JSONDecodeError as e:
            log(f" JSON lỗi: {e}")
            # Thử sửa lỗi nhỏ (dấu phẩy thừa)
            fixed = re.sub(r",\s*([\]}])", r"\1", json_text)
            mindmap_data = json.loads(fixed)

        log(" Parse JSON mindmap thành công.")

        # ===== 6. Gửi toàn bộ cây lên backend Spring Boot =====
        BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8080")

        payload = {
            "documentId": doc_id,
            "nodes": mindmap_data,
        }

        res = requests.post(
            f"{BACKEND_URL}/api/mindmap/import",
            json=payload,
            timeout=30,
        )

        if res.status_code != 200:
            raise Exception(f"Lỗi import mindmap: {res.status_code} - {res.text}")

        log(" Import mindmap thành công vào backend.")
        return {"status": "success", "data": mindmap_data}

    except Exception as e:
        log(f" Lỗi generate_mindmap_nodes: {e}")
        return {"error": str(e)}
