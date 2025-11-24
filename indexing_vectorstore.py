import os
import re
import sys
import uuid
import asyncio
import nest_asyncio
from typing import List
from dotenv import load_dotenv
import chromadb
# Thêm import cho time và pipeline từ transformers
import time
from transformers import AutoTokenizer, pipeline
from llama_index.core.schema import TextNode
# ==== LlamaIndex imports ====
from llama_parse import LlamaParse
from llama_index.core import Document, VectorStoreIndex, Settings, StorageContext
# Thêm các imports cho Extractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SemanticSplitterNodeParser, SentenceSplitter
from llama_index.core.extractors import KeywordExtractor, SummaryExtractor, TitleExtractor
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.vector_stores.chroma import ChromaVectorStore

# ==== Chuẩn bị AsyncIO ====
nest_asyncio.apply()
sys.stdout.reconfigure(encoding='utf-8')
# =======================================================
# Cấu hình môi trường & mô hình
# =======================================================
load_dotenv()

LLAMMAPARSE_API_KEY = os.getenv("LLAMMAPARSE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not LLAMMAPARSE_API_KEY or not GROQ_API_KEY:
    print("Thiếu API key! Vui lòng kiểm tra file .env.")
    sys.exit(1)

PERSIST_DIR = "./chroma_db"
CHROMA_COLLECTION = "document_rag"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_PAGE_TOKENS = 600
MIN_CHUNK_CHARS = 20
OVERLAP_CHARS = 30
MAX_CHUNK_TOKENS = 300

# === Khởi tạo model ===
llm = Groq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY)
embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
Settings.llm = llm
Settings.embed_model = embed_model
tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)

# Khởi tạo Summarizer cho SummaryExtractor (nếu sử dụng)
try:
    # Model này cần được download lần đầu.
    summarizer = pipeline("summarization", model="VietAI/vit5-base-vietnews-summarization")
    print("Summarization pipeline đã tải.")
except Exception as e:
    print(f"Không thể tải summarization model: {e}. SummaryExtractor sẽ bị bỏ qua.")
    summarizer = None


print(f"Groq + Embedding model đã sẵn sàng ({EMBED_MODEL_NAME})")

# =======================================================
# Các hàm tiện ích
# =======================================================

def clean_text(txt: str) -> str:
    txt = re.sub(r"\r\n?", "\n", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt.strip()

def page_end_ok(txt: str) -> bool:
    return bool(re.search(r"[.!?]['\"]?$", txt.strip()))

def count_tokens(text: str) -> int:
    max_len = tokenizer.model_max_length
    if len(text) > max_len * 5:
        text = text[:max_len * 5]
    try:
        return len(tokenizer.encode(text, max_length=max_len, truncation=True))
    except Exception:
        return len(text.split())

def assign_external_id_to_document(docs: List[Document], doc_name: str, external_id: str):
    for doc in docs:
        doc.id_ = external_id
        doc.metadata["document_id"] = doc_name
        doc.metadata["root_id_doc"] = external_id
    return docs

def assign_id_to_semantic_nodes(nodes: List[Document], root_id: str):
    for node in nodes:
        node_id = str(uuid.uuid4())
        node.id_ = node_id
        node.metadata["node_id"] = node_id
        node.metadata["root_id_doc"] = root_id
    return nodes

def manual_overlap(nodes: List[Document], overlap_chars: int):
    overlapped_nodes = []
    for i, node in enumerate(nodes):
        text = node.get_content().strip()
        if i < len(nodes) - 1:
            next_text = nodes[i + 1].get_content().strip()[:overlap_chars]
            node.set_content(text + " " + next_text)
        node.metadata["n_tokens"] = count_tokens(node.get_content())
        overlapped_nodes.append(node)
    return overlapped_nodes

# =======================================================
# Two-Tier Chunking (Semantic → Sentence)
# =======================================================

def split_large_nodes_with_sentence_strict(parents: List[Document], max_tokens: int):
    # (Hàm này được giữ nguyên, chỉ đảm bảo các metadata phân cấp được cập nhật)
    splitter = SentenceSplitter(chunk_size=250, chunk_overlap=0)
    final_nodes = []

    for parent in parents:
        root_id = parent.metadata.get("root_id_doc")
        parent_id = parent.id_
        text = parent.get_content()
        n_tok = count_tokens(text)

        if n_tok > max_tokens:
            subs = splitter.get_nodes_from_documents([Document(text=text)])
            child_ids = [str(uuid.uuid4()) for _ in subs]

            for i, sub in enumerate(subs):
                subtext = sub.get_content()
                node_child = Document(
                    text=subtext,
                    id_=child_ids[i],
                    metadata={
                        **parent.metadata,
                        "root_id": root_id,
                        "parent_id": parent_id,
                        "node_id": child_ids[i],
                        "child_index": i,
                        "child_count": len(subs),
                        "prev_id": child_ids[i - 1] if i > 0 else None,
                        "next_id": child_ids[i + 1] if i < len(subs) - 1 else None,
                        "n_tokens": count_tokens(subtext),
                        "is_leaf": True,
                    },
                )
                final_nodes.append(node_child)
        else:
            parent.metadata.update({
                "root_id": root_id,
                "parent_id": parent_id,
                "node_id": parent.id_,
                "child_index": 0,
                "child_count": 1,
                "n_tokens": n_tok,
                "is_leaf": True,
            })
            final_nodes.append(parent)
    return final_nodes

def two_tier_chunking(merged_docs, embed_model, min_chars, max_tokens):
    print("Bắt đầu Two-Tier Chunking...")
    sem_parser = SemanticSplitterNodeParser(embed_model=embed_model, breakpoint_percentile_threshold=90)
    parent_nodes = []
    for d in merged_docs:
        nodes = sem_parser.get_nodes_from_documents([d])
        nodes = assign_id_to_semantic_nodes(nodes, root_id=d.id_)
        parent_nodes.extend(nodes)
    print(f"  - Tạo ra {len(parent_nodes)} Semantic Node (Parent).")

    leaf_nodes = split_large_nodes_with_sentence_strict(parent_nodes, max_tokens)
    print(f"  - Chia nhỏ thành {len(leaf_nodes)} Leaf Node.")

    refined_nodes = []
    for node in leaf_nodes:
        text = node.get_content().strip()
        if len(text) < min_chars and refined_nodes:
            prev = refined_nodes[-1]
            merged_text = prev.get_content().strip() + " " + text
            prev.set_content(merged_text)
            prev.metadata["n_tokens"] = count_tokens(merged_text)
        else:
            refined_nodes.append(node)
            
    print(f"  - Gộp các node nhỏ (<{min_chars} ký tự) còn {len(refined_nodes)} node cuối cùng.")
    return refined_nodes

# =======================================================
# CHẠY EXTRACTORS SAU KHI CHUNK
# =======================================================

def run_extractor_pipeline(nodes: List[Document], llm):
    """Chạy pipeline extractor chỉ với KeywordExtractor"""
    print("\nĐang chạy extractor để tạo metadata (chỉ Keywords)...")

    text_nodes = [
        TextNode(text=p.text, metadata=p.metadata, id_=p.id_)
        for p in nodes
    ]

    extractors = [
        KeywordExtractor(llm=llm, max_keywords=5)
    ]

    pipeline = IngestionPipeline(transformations=extractors)
    enriched_nodes = []

    batch_size = 10  # có thể tăng lên nếu nhẹ hơn
    for i in range(0, len(text_nodes), batch_size):
        batch = text_nodes[i:i + batch_size]
        try:
            result = pipeline.run(nodes=batch)
            enriched_nodes.extend(result)
            print(f"Batch {i//batch_size + 1}/{len(text_nodes)//batch_size + 1} hoàn tất ({len(result)} nodes)")
        except Exception as e:
            print(f"Lỗi batch {i//batch_size + 1}: {e}")
            print("Đợi 10s rồi thử lại...")
            time.sleep(10)

    print(f"\nTổng số node đã gắn keyword metadata: {len(enriched_nodes)}")

    for node in enriched_nodes:
        for key, value in list(node.metadata.items()):
            if isinstance(value, str) and len(value) > 500:
                node.metadata[key] = value[:500] + "..."

    return enriched_nodes



# =======================================================
# Lưu index vào Chroma
# =======================================================

def build_index_in_chroma(nodes: List[Document], storage_context: StorageContext, embed_model, collection_name, persist_dir):
    print(f"Đang tạo index trong Chroma (collection: {collection_name})...")

    # Đảm bảo node là TextNode hoặc Document và có đủ thông tin
    index = VectorStoreIndex.from_documents(nodes, storage_context=storage_context, embed_model=embed_model)
    print(f"Đã lưu {len(nodes)} node vào Chroma ({persist_dir})")
    return index

# =======================================================
# Parse PDF và xử lý chính
# =======================================================

async def parse_single_pdf(pdf_path: str, parser: LlamaParse):
    file_name = os.path.basename(pdf_path)
    print(f"📘 Đang phân tích PDF: {file_name}")

    # (Giữ nguyên logic parse và gộp trang)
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
        if page_end_ok(t) or count_tokens(buffer) > MAX_PAGE_TOKENS:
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
# Main async (Luồng xử lý chính)
# =======================================================

async def main_async(pdf_path: str, external_doc_id: str):
    print("--- Bắt đầu Quy trình RAG Builder ---")
    if not os.path.exists(PERSIST_DIR):
        os.makedirs(PERSIST_DIR)

    db = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = db.get_or_create_collection(CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    parser = LlamaParse(api_key=LLAMMAPARSE_API_KEY)
    
    # 1. Parse và gộp trang
    merged_docs = await parse_single_pdf(pdf_path, parser)
    if not merged_docs:
        return

    file_name = os.path.basename(pdf_path)
    merged_docs = assign_external_id_to_document(merged_docs, doc_name=file_name, external_id=external_doc_id)
    
    # 2. Two-Tier Chunking
    nodes = two_tier_chunking(merged_docs, embed_model, MIN_CHUNK_CHARS, MAX_CHUNK_TOKENS)
    
    # 3. Chạy Extractor để gắn metadata (Keywords)
    nodes = run_extractor_pipeline(nodes, llm=llm)
    
    # 4. Thêm Overlap thủ công
    nodes = manual_overlap(nodes, OVERLAP_CHARS)
    print(f"Thêm Overlap ({OVERLAP_CHARS} ký tự): Hoàn thành.")

    # 5. Build Index (Embedding và Lưu trữ)
    build_index_in_chroma(nodes, storage_context, embed_model, CHROMA_COLLECTION, PERSIST_DIR)
    print("Index đã được tạo thành công!")

# =======================================================
# Entry point
# =======================================================

def main():
    if len(sys.argv) < 3:
        print("Dùng: python rag_builder_with_extractors.py <duong_dan_pdf> <document_id>")
        print('Ví dụ: python rag_builder_with_extractors.py "data/my_document.pdf" "DOC-XYZ"')
        sys.exit(1)
        
    pdf_path = sys.argv[1]
    external_doc_id = sys.argv[2]
    
    if not os.path.exists(pdf_path):
        print(f"Lỗi: Không tìm thấy file tại đường dẫn: {pdf_path}")
        sys.exit(1)

    try:
        asyncio.run(main_async(pdf_path, external_doc_id))
    except Exception as e:
        print(f"\n Đã xảy ra lỗi nghiêm trọng trong luồng chính: {e}")
        # Gợi ý kiểm tra môi trường
        print("Vui lòng kiểm tra lại API keys và đảm bảo các thư viện đã được cài đặt (llama-index-vector-stores-chroma, chromadb, python-dotenv, transformers, v.v.).")

if __name__ == "__main__":
    main()