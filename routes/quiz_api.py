from fastapi import APIRouter
from pydantic import BaseModel
from config.logging_utils import log
from config.settings import BACKEND_URL
from retriever import retriever_manager, llm
import requests, json, re

router = APIRouter()

# ===============================
# MODELS
# ===============================
class UserAnswer(BaseModel):
    questionText: str
    userAnswer: bool | None = None  # true/false/null

class AutoQuizRequest(BaseModel):
    doc_id: str
    numQuestions: int = 10
    results: list[UserAnswer] | None = None


# ===============================
# MAIN ENDPOINT
# ===============================
@router.post("/auto-generate-quiz")
async def auto_generate_quiz(req: AutoQuizRequest):
    """
    Sinh tự động bộ câu hỏi dựa vào kết quả người dùng — tập trung vào các câu sai hoặc chưa làm.
    Có bước tóm tắt trước để tránh quá giới hạn token.
    """
    try:
        log(f"🧠 Auto generate quiz for document {req.doc_id}")

        # === 1️⃣ Lấy toàn bộ nội dung summary nodes ===
        summary_index = retriever_manager.get_summary_index(req.doc_id)
        if not summary_index:
            raise Exception(f"Không tìm thấy summary_index cho doc_id={req.doc_id}")

        nodes = summary_index.docstore.docs.values()
        all_text = "\n\n".join([n.get_content() for n in nodes if n.get_content().strip()])
        log(f"📚 Tổng số đoạn nội dung summary: {len(list(nodes))}")

        # === 2️⃣ Giới hạn độ dài nếu nội dung quá lớn (tránh lỗi 413) ===
        MAX_CHARS = 8000
        if len(all_text) > MAX_CHARS:
            all_text = all_text[:MAX_CHARS] + "\n...(đã cắt bớt nội dung)..."
            log("⚠️ Đã cắt bớt nội dung tài liệu để tránh vượt token limit.")

        # === 3️⃣ Tóm tắt nội dung trước khi sinh câu hỏi ===
        summary_prompt = f"""
Hãy đọc nội dung sau và tóm tắt lại ngắn gọn, súc tích, theo dạng các mục chính (bullet points hoặc đề mục).
Tập trung vào các khái niệm, quy trình, ví dụ và phần kiến thức trọng tâm.

Nội dung tài liệu:
---
{all_text}
---

Chỉ trả về phần tóm tắt, không cần giải thích thêm.
"""
        summary_response = llm.complete(summary_prompt)
        doc_summary = summary_response.text.strip()
        log(f"✅ Đã tóm tắt xong tài liệu (độ dài: {len(doc_summary)} ký tự)")

        # === 4️⃣ Xử lý kết quả người dùng ===
        wrong_questions = []
        if req.results:
            for q in req.results:
                if q.userAnswer is False or q.userAnswer is None:
                    wrong_questions.append(q.questionText)

        # === 5️⃣ Tạo prompt sinh quiz ===
        if wrong_questions:
            user_feedback_text = "\n".join([f"- {q}" for q in wrong_questions])
            prompt = f"""
Người học đã sai hoặc chưa trả lời các câu hỏi sau:
{user_feedback_text}

Dựa trên bản tóm tắt nội dung tài liệu dưới đây, hãy tạo ra {req.numQuestions} câu hỏi trắc nghiệm *mới* giúp họ luyện tập các phần kiến thức này.
⚠️ Không được trùng lại các câu hỏi cũ.
⚙️ Độ khó tăng dần nhẹ, tập trung vào những chủ đề người học làm sai.

Yêu cầu:
- Mỗi câu có 4 lựa chọn A–D.
- Chỉ 1 đáp án đúng.
- Trả về duy nhất JSON hợp lệ theo cấu trúc sau:

{{
  "title": "Quiz cải thiện kỹ năng",
  "questions": [
    {{
      "questionText": "Câu hỏi 1?",
      "options": [
        {{"optionLabel": "A", "optionText": "..." }},
        {{"optionLabel": "B", "optionText": "..." }},
        {{"optionLabel": "C", "optionText": "..." }},
        {{"optionLabel": "D", "optionText": "..." }}
      ],
      "correctLabel": "C"
    }}
  ]
}}

Bản tóm tắt nội dung tài liệu:
---
{doc_summary}
---
            """
        else:
            prompt = f"""
Dựa trên bản tóm tắt tài liệu dưới đây, hãy tạo ra {req.numQuestions} câu hỏi trắc nghiệm (quiz).
Mỗi câu có 4 lựa chọn A–D, chỉ 1 đáp án đúng.
Trả về duy nhất JSON hợp lệ theo cấu trúc sau:

{{
  "title": "Trắc nghiệm kiến thức tổng hợp",
  "questions": [
    {{
      "questionText": "Câu hỏi 1?",
      "options": [
        {{"optionLabel": "A", "optionText": "..." }},
        {{"optionLabel": "B", "optionText": "..." }},
        {{"optionLabel": "C", "optionText": "..." }},
        {{"optionLabel": "D", "optionText": "..." }}
      ],
      "correctLabel": "B"
    }}
  ]
}}

Bản tóm tắt nội dung tài liệu:
---
{doc_summary}
---
            """

        # === 6️⃣ Gọi LLM để sinh quiz ===
        llm_response = llm.complete(prompt)
        raw_output = llm_response.text.strip()

        # === 7️⃣ Làm sạch JSON trả về ===
        raw_output = re.sub(r"^```(?:json)?", "", raw_output).strip()
        raw_output = re.sub(r"```$", "", raw_output).strip()
        match = re.search(r"(\{[\s\S]*\})", raw_output)
        json_text = match.group(1).strip() if match else raw_output

        quiz_data = json.loads(json_text)

        # === 8️⃣ Gửi kết quả sang Spring Boot để lưu ===
        backend_api = f"{BACKEND_URL}/api/quiz/auto-import"
        payload = {"documentId": req.doc_id, **quiz_data}
        res = requests.post(backend_api, json=payload)

        if res.status_code != 200:
            log(f"❌ Spring API error: {res.text}")
            raise Exception(f"Spring API error: {res.text}")

        mode = "improved" if wrong_questions else "new"
        log(f"✅ Quiz ({mode}) created successfully for doc_id={req.doc_id}")
        return {"status": "success", "mode": mode, "quizSet": quiz_data}

    except Exception as e:
        log(f"❌ Error in auto_generate_quiz: {e}")
        return {"status": "error", "message": str(e)}
