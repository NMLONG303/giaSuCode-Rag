from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from config.logging_utils import log
from llama_index.core import Settings
import json

router = APIRouter(prefix="/quiz-feedback", tags=["Quiz Feedback"])

# 🧩 Dữ liệu FE gửi lên
class QuestionResult(BaseModel):
    question: str
    status: str  # "Đúng" hoặc "Sai"

class FeedbackRequest(BaseModel):
    quizId: str
    total: int
    correct: int
    questions: list[QuestionResult]


def format_feedback(feedback_data: dict) -> str:
    strengths = feedback_data.get("strengths", [])
    weaknesses = feedback_data.get("weaknesses", [])
    improvement = feedback_data.get("improvement", [])

    formatted = "🎯 **Đánh giá kết quả học tập**\n\n"

    formatted += "**💪 Điểm mạnh:**\n"
    if strengths:
        formatted += "".join(f"- {s}\n" for s in strengths)
    else:
        formatted += "- Không có điểm mạnh nổi bật.\n"

    formatted += "\n**⚠️ Điểm yếu:**\n"
    if weaknesses:
        formatted += "".join(f"- {w}\n" for w in weaknesses)
    else:
        formatted += "- Không phát hiện điểm yếu rõ ràng.\n"

    formatted += "\n**📈 Hướng cải thiện:**\n"
    if improvement:
        formatted += "".join(f"- {i}\n" for i in improvement)
    else:
        formatted += "- Tiếp tục duy trì phong độ tốt.\n"

    return formatted


@router.post("/")
async def generate_quiz_feedback(req: FeedbackRequest):
    """
    API sinh nhận xét chi tiết dựa vào kết quả quiz người dùng làm
    """
    try:
        log(f"🧠 Sinh nhận xét quiz cho quiz_id={req.quizId}")

        # Tổng hợp dữ liệu câu hỏi
        question_summary = "\n".join(
            [f"- {q.question} → {q.status}" for q in req.questions]
        )

        # 🧾 Prompt yêu cầu LLM phản hồi chi tiết theo yêu cầu mới
        prompt = f"""
        Bạn là một gia sư ảo chuyên nghiệp. Hãy đánh giá kết quả bài quiz của học sinh dựa trên dữ liệu dưới đây:
        - Tổng số câu hỏi: {req.total}
        - Số câu trả lời đúng: {req.correct}
        - Danh sách câu hỏi và trạng thái:
        {question_summary}

        Hãy phân tích như một giáo viên thực thụ, chỉ ra:
        1. Các **phần hoặc kỹ năng mà học sinh thể hiện tốt (điểm mạnh)**.
        2. Các **phần hoặc kỹ năng còn yếu (điểm yếu)**.
        3. Các **mục tiêu cần cải thiện cụ thể**.

        Trả về **JSON duy nhất**, không thêm giải thích, theo định dạng:
        {{
          "strengths": ["..."],
          "weaknesses": ["..."],
          "improvement": ["..."]
        }}
        """

        # 🧠 Gọi Groq LLM từ config
        llm = Settings.llm
        response = llm.complete(prompt)
        feedback_text = response.text.strip()

        # 🧩 Parse JSON an toàn
        try:
            parsed = json.loads(feedback_text)
        except json.JSONDecodeError:
            log("⚠️ Không parse được JSON, trả nguyên text.")
            parsed = {"strengths": [], "weaknesses": [], "improvement": [feedback_text]}

        formatted_feedback = format_feedback(parsed)

        log(f"✅ Feedback sinh bởi LLM: {feedback_text[:200]}...")

        return {
            "quizId": req.quizId,
            "total": req.total,
            "correct": req.correct,
            "feedback": formatted_feedback,  # ✅ Trả về feedback đã format
        }

    except Exception as e:
        log(f"❌ Lỗi sinh feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))
