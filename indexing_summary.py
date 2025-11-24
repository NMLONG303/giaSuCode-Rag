import os
import re
import sys
import uuid
import asyncio
import nest_asyncio
from dotenv import load_dotenv

from llama_parse import LlamaParse
from llama_index.core import Document, SummaryIndex, Settings
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

sys.stdout.reconfigure(encoding='utf-8')
# =======================================================
# Cấu hình môi trường
# =======================================================
nest_asyncio.apply()
load_dotenv()

LLAMMAPARSE_API_KEY = os.getenv("LLAMMAPARSE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not LLAMMAPARSE_API_KEY or not GROQ_API_KEY:
    print("Thiếu API key! Vui lòng kiểm tra file .env hoặc truyền trực tiếp trong code.")
    sys.exit(1)

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# =======================================================
# Hàm tiện ích
# =======================================================
def clean_text(txt: str) -> str:
    txt = re.sub(r"\r\n?", "\n", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip()

def page_end_ok(txt: str) -> bool:
    return bool(re.search(r"[.!?]['\"]?$", txt.strip()))

# =======================================================
# Parse & merge 1 file PDF duy nhất
# =======================================================
async def parse_single_pdf(pdf_path: str, parser: LlamaParse):
    file_name = os.path.basename(pdf_path)
    print(f"Đang phân tích PDF: {file_name}")

    try:
        pages = await parser.aload_data(pdf_path)
    except Exception as e:
        print(f"Lỗi khi phân tích PDF: {e}")
        return []

    merged_docs, buffer, pages_accum = [], "", []
    for i, p in enumerate(pages):
        t = clean_text(p.text)
        buffer = (buffer + " " + t).strip() if buffer else t
        pages_accum.append(i + 1)
        if page_end_ok(t) or len(buffer.split()) > 600:
            merged_docs.append(Document(
                text=buffer,
                metadata={"pages": ",".join(map(str, pages_accum)), "source": file_name},
            ))
            buffer, pages_accum = "", []

    if buffer:
        merged_docs.append(Document(
            text=buffer,
            metadata={"pages": ",".join(map(str, pages_accum)), "source": file_name},
        ))

    print(f"Tổng cộng {len(merged_docs)} document (sau khi gộp).")
    return merged_docs

# =======================================================
# Semantic Chunking + Merge nhỏ
# =======================================================
def semantic_chunk_and_merge(docs, embed_model, min_chars=20):
    sem_parser = SemanticSplitterNodeParser(embed_model=embed_model, breakpoint_percentile_threshold=90)
    all_nodes_by_doc = [sem_parser.get_nodes_from_documents([d]) for d in docs]
    result_nodes = []

    for doc_idx, nodes in enumerate(all_nodes_by_doc):
        if len(nodes) > 1:
            result_nodes.extend(nodes[:-1])

        if doc_idx < len(all_nodes_by_doc) - 1 and nodes:
            last_node = nodes[-1]
            next_first = all_nodes_by_doc[doc_idx + 1][0]
            merged_text = last_node.text.strip() + "\n" + next_first.text.strip()
            merged_node = Document(
                text=merged_text,
                metadata={**last_node.metadata, "merged": True, "doc_link": f"{doc_idx}->{doc_idx+1}"}
            )
            result_nodes.append(merged_node)
            all_nodes_by_doc[doc_idx + 1] = all_nodes_by_doc[doc_idx + 1][1:]

    cleaned_nodes = []
    for node in result_nodes:
        text = node.text.strip()
        if len(text) < min_chars and cleaned_nodes:
            prev = cleaned_nodes[-1]
            merged_text = prev.text.strip() + " " + text
            cleaned_nodes[-1] = Document(text=merged_text, metadata=prev.metadata)
        else:
            cleaned_nodes.append(node)

    print(f"Tổng số node sau chunk & merge: {len(cleaned_nodes)}")
    return cleaned_nodes

# =======================================================
# Sinh summary & lưu index
# =======================================================
async def main_async(pdf_path: str, external_doc_id: str):
    print("Bắt đầu tạo SummaryIndex cho 1 tài liệu...")

    llm = Groq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY)
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    Settings.llm = llm
    Settings.embed_model = embed_model

    parser = LlamaParse(api_key=LLAMMAPARSE_API_KEY, result_type="markdown")

    # Parse file
    merged_docs = await parse_single_pdf(pdf_path, parser)
    if not merged_docs:
        print("Không thể parse tài liệu.")
        return

    # Chunk
    parents = semantic_chunk_and_merge(merged_docs, embed_model)
    summarized_docs = []

    print("\nĐang sinh summary cho từng node...")
    for i, doc in enumerate(parents, 1):
        content = doc.text.strip()
        prompt = f"Tóm tắt nội dung sau thành 3-5 câu ngắn gọn, giữ ý chính:\n\n{content}"
        try:
            summary_text = llm.complete(prompt).text.strip()
        except Exception as e:
            print(f"Lỗi sinh summary cho node {i}: {e}")
            summary_text = "Không thể sinh summary."

        # Metadata rút gọn để tránh lỗi
        short_summary = summary_text[:500].replace("\n", " ")

        doc.metadata = {
            "source": doc.metadata.get("source", ""),
            "pages": doc.metadata.get("pages", ""),
            "summary_short": short_summary
        }

        summarized_docs.append(doc)
        print(f"Node {i}: đã sinh summary ({len(summary_text)} ký tự, metadata rút gọn còn {len(short_summary)}).")

    print("\nĐang tạo SummaryIndex...")
    summary_index = SummaryIndex.from_documents(summarized_docs, embed_model=embed_model)

    persist_path = f"./summary_index/{external_doc_id}"
    summary_index.storage_context.persist(persist_dir=persist_path)
    print(f" SummaryIndex đã lưu tại: {persist_path}")

# =======================================================
# Entry point
# =======================================================
def main():
    if len(sys.argv) < 3:
        print("Cách dùng:")
        print("  python summary_index_builder.py <duong_dan_pdf> <document_id>")
        print('Ví dụ: python summary_index_builder.py "data/my_doc.pdf" "DOC_123"')
        sys.exit(1)

    pdf_path = sys.argv[1]
    external_doc_id = sys.argv[2]

    if not os.path.exists(pdf_path):
        print(f"Không tìm thấy file PDF: {pdf_path}")
        sys.exit(1)

    try:
        asyncio.run(main_async(pdf_path, external_doc_id))
    except Exception as e:
        print(f"Lỗi trong quá trình xử lý: {e}")

if __name__ == "__main__":
    main()
