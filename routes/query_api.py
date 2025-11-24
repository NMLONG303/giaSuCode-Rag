from fastapi import APIRouter
from pydantic import BaseModel
from config.logging_utils import log
from config.settings import BACKEND_URL
from dotenv import load_dotenv
from llama_index.core import QueryBundle
from retriever import retriever_manager, llm

from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.core.llms import ChatMessage

from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import RetrieverTool, ToolMetadata
from llama_index.core.query_engine import RetrieverQueryEngine, TransformQueryEngine
from llama_index.core.indices.query.query_transform.base import (
    HyDEQueryTransform,
    StepDecomposeQueryTransform
)
from llama_index.core.prompts import PromptTemplate

import json
import re
from typing import Any

# ==========================================================
#  Router
# ==========================================================
router = APIRouter()

# ==========================================================
#  Chat Store dùng để ghi lại lịch sử hội thoại → phục vụ HyDE
# ==========================================================
chat_store = SimpleChatStore()


def get_history_text(session_id: str):
    """Chỉ lấy tối đa 3 tin nhắn gần nhất của user và log ra xem lấy gì."""
    if session_id not in chat_store.store:
        return ""

    msgs = chat_store.store[session_id]

    # Lọc chỉ tin nhắn của user
    user_msgs = [m for m in msgs if m.role == "user"]

    # Chỉ lấy 3 user messages gần nhất
    last_msgs = user_msgs[-3:]

    # Đảo ngược → tin mới nhất ở đầu
    last_msgs = list(reversed(last_msgs))

    # Log để kiểm tra
    print("\n================= USER HISTORY DEBUG =================")
    for i, m in enumerate(last_msgs, 1):
        print(f"{i}. (user) -> {m.content}")
    print("======================================================\n")

    # Build text cho HyDE
    text = []
    for m in last_msgs:
        text.append(f"User: {m.content}")

    return "\n".join(text)



def save_message(session_id: str, role: str, content: str):
    """Lưu một tin nhắn vào SimpleChatStore."""
    msg = ChatMessage(role=role, content=content)
    chat_store.add_message(session_id, msg)

def filter_rerank_compress(
    nodes: list,
    score_threshold: float = 0.3,
    max_tokens_per_node: int = 50
):
    """Filter, rerank, compress sau khi retrieve"""
    if not nodes:
        return [], ""

    # --- FILTER: loại bỏ đoạn score thấp ---
    filtered_nodes = [n for n in nodes if float(getattr(n, "score", 0.0)) >= score_threshold]
    if not filtered_nodes:
        return [], ""

    # --- RERANK: sắp xếp đoạn quan trọng lên đầu ---
    reranked_nodes = sorted(filtered_nodes, key=lambda n: float(getattr(n, "score", 0.0)), reverse=True)

    # --- COMPRESS: rút gọn text mỗi node ---
    compressed_texts = []
    for n in reranked_nodes:
        text = n.get_content()
        if len(text.split()) > max_tokens_per_node:
            text = " ".join(text.split()[:max_tokens_per_node]) + "..."
        compressed_texts.append(text)

    combined_text = "\n".join(compressed_texts)
    return reranked_nodes, combined_text

# ==========================================================
#  HYDE Prompt
# ==========================================================
hyde_prompt_text = (
    "Bạn là chuyên gia lập trình và phân tích ngôn ngữ tự nhiên.\n"
    "Nhiệm vụ của bạn là hiểu ngữ cảnh nhiều lượt hội thoại và viết lại một mô tả truy vấn rõ ràng.\n\n"

    "=== Lịch sử hội thoại ===\n"
    "{chat_history}\n"
    "=========================\n\n"

    "=== Câu hỏi hiện tại ===\n"
    "{query_str}\n\n"

    "Yêu cầu:\n"
    "1. Thay thế đại từ mơ hồ bằng đúng đối tượng trước đó.\n"
    "2. Sửa lỗi chính tả/viết tắt.\n"
    "3. Viết lại câu hỏi tự nhiên, đủ nghĩa.\n"
    "4. Không trả lời → chỉ viết lại truy vấn.\n"
)

hyde_prompt = PromptTemplate(hyde_prompt_text)
hyde_transform = HyDEQueryTransform(llm=llm, hyde_prompt=hyde_prompt)

# ==========================================================
#  Decompose Prompt
# ==========================================================
decompose_prompt_text = (
    "Hãy tách câu hỏi sau thành các câu hỏi con ngắn gọn theo nguyên tắc 5W1H:\n\n"
    "Câu hỏi: {query_str}\n\n"
    "Truy vấn con:"
)

decompose_prompt = PromptTemplate(decompose_prompt_text)

decompose_transform = StepDecomposeQueryTransform(
    llm=llm, step_decompose_query_prompt=decompose_prompt
)

# ==========================================================
#  TOOL SELECTOR
# ==========================================================
retriever_tools = [
    RetrieverTool(
        retriever=None,
        metadata=ToolMetadata(
            name="summary_retriever",
            description="Dùng khi cần tóm tắt, overview."
        )
    ),
    RetrieverTool(
        retriever=None,
        metadata=ToolMetadata(
            name="vector_retriever",
            description="Dùng cho câu hỏi chi tiết, tìm kiếm ngữ nghĩa."
        )
    ),
]

custom_prompt_text = """
Bạn là hệ thống chọn công cụ truy vấn phù hợp.

1. summary_retriever → tóm tắt / overview  
2. vector_retriever → câu hỏi chi tiết, phân tích

Câu hỏi:
{query_str}

Trả về JSON:
{
    "choice": "<tên công cụ>",
    "reason": "<giải thích>"
}
"""

selector = LLMSingleSelector.from_defaults(
    llm=llm,
    prompt_template_str=custom_prompt_text
)
# ------------------------------
# Router prompt: phân loại 3 nhánh
# ------------------------------

def route_question(question: str):
    prompt = f"""
    Bạn là bộ phân loại câu hỏi. Phân loại câu sau vào 1 trong 3 loại:

    1) rag     -> câu hỏi cần truy xuất nội dung từ tài liệu
    2) general -> câu hỏi kiến thức chung / không dùng tài liệu
    3) system  -> câu hỏi về hệ thống (VD: bạn là ai, ai tạo ra bạn)

    Câu hỏi: "{question}"

    CHỈ TRẢ VỀ JSON THUẦN:
    {{
        "route": "<rag|general|system>",
        "reason": "ngắn gọn",
        "confidence": 0.0
    }}

    Không giải thích, không thêm chữ, không markdown.
    """

    try:
        raw = llm.complete(prompt).text.strip()

        # 1) loại bỏ ```json ... ```
        raw = re.sub(r"```.*?```", "", raw, flags=re.S).strip()

        # 2) chỉ lấy phần JSON bằng regex
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise ValueError("Không tìm thấy JSON trong response của LLM")

        json_text = match.group(0)

        # 3) parse JSON
        data = json.loads(json_text)

        return {
            "route": data.get("route", "rag"),
            "reason": data.get("reason", "no-reason"),
            "confidence": float(data.get("confidence", 0.7)),
        }

    except Exception as e:
        log(f"[ROUTER JSON ERROR] {e} — RAW = {raw if 'raw' in locals() else ''}")
        return {
            "route": "rag",
            "reason": "router-fallback",
            "confidence": 0.5
        }

    
choices = [tool.metadata for tool in retriever_tools]
def choose_retriever(question: str):
    try:
        result = selector.select(choices, query=question)
        return result.name
    except:
        # fallback thủ công
        return "summary_retriever" if "tóm tắt" in question.lower() else "vector_retriever"


# ==========================================================
#  Schema
# ==========================================================
class QueryRequest(BaseModel):
    doc_id: str
    question: str
    top_k: int = 5
    session_id: str = "default_session"


class QueryResponse(BaseModel):
    answer: str
    sources: list[Any] = []


# ==========================================================
#  QUERY ROUTER
# ==========================================================
@router.post("/query", response_model=QueryResponse)
async def query_rag(req: QueryRequest):
    doc_id = req.doc_id
    question = req.question.strip()
    session_id = req.session_id
    top_k = req.top_k

    log(f"Query doc_id={doc_id}, question={question}")

    # Lưu câu hỏi user vào lịch sử
    save_message(session_id, "user", question)
    # ----------------------------
    # QUERY ROUTING (3 hướng)
    # ----------------------------
    route_info = route_question(question)
    route = route_info["route"]
    conf = route_info["confidence"]
    log(f"[ROUTER] route={route}, conf={conf}, reason={route_info.get('reason')}")

    # 1) system -> trả lời persona/hệ thống ngay
    if route == "system" and conf >= 0.6:
        system_answer = (
            "Tôi là hệ thống gia sư lập trình được xây dựng bằng công nghệ RAG và llamaindex có tên là Gia Sư Code."
            "Tôi được xây dựng bởi hai sinh viên Nguyễn Minh Long và Đoàn Quang Quý là sinh viên trường Đại Học Công Nghiệp TP.HCM."
            "Tôi giúp phân tích câu hỏi, truy xuất nội dung tài liệu và hỗ trợ học tập."
        )
        save_message(session_id, "assistant", system_answer)
        return QueryResponse(answer=system_answer, sources=[])

    # 2) general -> LLM trả lời trực tiếp (không dùng RAG)
    if route == "general" and conf >= 0.6:
        try:
            # Gọi LLM trực tiếp — nếu wrapper của bạn khác, thay .complete(...) bằng method tương ứng.
            resp = llm.chat([ChatMessage(role="user", content=question)])
            direct_answer = resp.message.content
        except Exception:
            # fallback: hyde transform rồi gọi llm
            direct_answer = llm.complete(f"Trả lời ngắn: {question}").text
        save_message(session_id, "assistant", direct_answer)
        return QueryResponse(answer=direct_answer, sources=[])
    if route == "rag":
    # 3) Nếu route == "rag" hoặc confidence thấp -> tiếp tục RAG flow
    # (log và tiếp tục các bước hiện tại để retrieve + rerank + synthesize)
        log(f"[ROUTER] proceed to RAG (route={route}, conf={conf})")


        sources = []

        # ===== Lấy lịch sử hội thoại =====
        history_text = get_history_text(session_id)

        # Inject vào HyDE prompt
        hyde_prompt_with_history = PromptTemplate(
            hyde_prompt_text.replace("{chat_history}", history_text)
        )

        hyde_transform_with_history = HyDEQueryTransform(
            llm=llm,
            hyde_prompt=hyde_prompt_with_history
        )

        try:
            # Lấy retriever
            retriever = retriever_manager.get_vector_retriever(doc_id, top_k)
            summary_index = retriever_manager.get_summary_index(doc_id)

            # Tool selector
            selected_tool = choose_retriever(question)
            log(f"Tool selected = {selected_tool}")

            # =====================================================
            # 1) SUMMARY MODE
            # =====================================================
            if selected_tool == "summary_retriever" and summary_index:
                engine = summary_index.as_query_engine(similarity_top_k=2)
                response = engine.query(question)
                

            # =====================================================
            # 2) VECTORSTORE MODE
            # =====================================================
            else:
                base_engine = RetrieverQueryEngine.from_args(retriever)

                # --- HyDE ---
                hyde_engine = TransformQueryEngine(
                    query_engine=base_engine,
                    query_transform=hyde_transform_with_history
                )

                hyde_result = hyde_engine.query(question)
                hyde_query = hyde_result.response

                # --- StepDecompose nếu câu hỏi phức tạp ---
                is_complex = (
                    len(question.split()) > 10
                    or "giải thích" in question.lower()
                    or "tại sao" in question.lower()
                )

                if is_complex:
                    decompose_engine = TransformQueryEngine(
                        query_engine=base_engine,
                        query_transform=decompose_transform
                    )
                    decompose_result = decompose_engine.query(hyde_query)
                    final_query = decompose_result.response
                else:
                    final_query = hyde_query

                log(f"[Vector Mode] Final query = {final_query}")

                # 1) Lấy engine vector
                engine = RetrieverQueryEngine.from_args(
                    retriever=retriever,
                    response_mode="compact",
                    llm=llm
                )


                log("[STEP 1] Retriever initialized.")

                # 2) Retrieve thô
                log("[STEP 2] Retrieving nodes...")
                qb = QueryBundle(query_str=final_query)
                nodes = retriever.retrieve(qb)
                log(f"[Retrieve] Got {len(nodes)} nodes.")

                # Log chi tiết nodes
                for i, n in enumerate(nodes, 1):
                    preview = n.get_content()[:200].replace("\n", " ")
                    log(f"--- Node {i} ---")
                    log(f"Score: {n.score}")
                    log(f"Text: {preview}...")

                # 3) RERANK bằng SentenceTransformerRerank
                from llama_index.core.postprocessor import SentenceTransformerRerank

                log("[STEP 3] Reranking with SentenceTransformerRerank...")
                reranker = SentenceTransformerRerank(
                    model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                    top_n=top_k
                )
                reranked_nodes = reranker.postprocess_nodes(nodes, qb)
                log(f"[RERANK] {len(reranked_nodes)} nodes kept")

                for i, n in enumerate(reranked_nodes, 1):
                    preview = n.get_content()[:200].replace("\n", " ")
                    log(f"--- Reranked Node {i} ---")
                    log(f"Relevance Score: {n.score}")
                    log(f"Text: {preview}...")

                # 4) Synthesizer
                from llama_index.core.response_synthesizers import get_response_synthesizer

                log("[STEP 4] Synthesizing answer with LLM...")
                synthesizer = get_response_synthesizer(
                    llm=llm,
                    response_mode="compact"
                )

                response = synthesizer.synthesize(
                    query=final_query,
                    nodes=reranked_nodes
                )

                log("[DONE] Final answer generated.")

            # ===== Collect sources =====
            if hasattr(response, "source_nodes"):
                for node in response.source_nodes:
                    sources.append({
                        "text": node.get_content(),
                        "score": float(node.score) if (hasattr(node, "score") and node.score is not None) else None,
                        "metadata": node.metadata or {},
                    })

            # Lưu phản hồi vào lịch sử hội thoại
            save_message(session_id, "assistant", response.response)

            return QueryResponse(
                answer=response.response,
                sources=sources
            )

        except Exception as e:
            log(f"❌ Error: {e}")
            return QueryResponse(
                answer=f"Lỗi: {e}",
                sources=[]
            )
