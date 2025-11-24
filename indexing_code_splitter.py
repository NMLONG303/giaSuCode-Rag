import os
import sys
import json
import uuid
import chromadb
from dotenv import load_dotenv
from typing import List, Any
from llama_index.core import Document as LlamaDocument
from llama_index.core.node_parser import CodeSplitter
from llama_index.core.schema import BaseNode
from llama_index.core import SummaryIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

# ensure prints can handle UTF-8 on Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# ========== CONFIG ==========
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("Warning: Missing GROQ_API_KEY in .env — LLM calls will fail.")
PERSIST_DIR = "./chroma_db"
CHROMA_COLLECTION = "document_rag"
SUMMARY_INDEX_DIR = "./summary_index"
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

# LLM & embedding init
try:
    llm = Groq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY)
except Exception as e:
    llm = None
    print(f"Warning: Could not initialize Groq LLM: {e}")

try:
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
except Exception as e:
    embed_model = None
    print(f"Warning: Could not initialize HuggingFaceEmbedding: {e}")

# Try to infer embedding dims (fallback to 384)
def _get_embedding_dims():
    try:
        dims = getattr(embed_model, "embedding_dims", None)
        if isinstance(dims, int) and dims > 0:
            return dims
    except Exception:
        pass
    return 384

EMBED_DIMS = _get_embedding_dims()

# extension -> language
EXT_TO_LANG = {
    ".py": "python",
    ".cpp": "cpp",
    ".c": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".java": "java",
    ".js": "javascript",
    ".ts": "typescript",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".php": "php",
    ".rb": "ruby",
}

# ========= Helpers ==========
def short_str(s: Any, max_len: int = 500) -> str:
    if s is None:
        return ""
    s = str(s)
    return s if len(s) <= max_len else s[:max_len] + "..."

def clean_metadata_dict(md: dict) -> dict:
    out = {}
    for k, v in (md or {}).items():
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            try:
                out[k] = json.dumps(v, ensure_ascii=False)
            except Exception:
                out[k] = str(v)
            continue
        if isinstance(v, dict):
            try:
                out[k] = json.dumps(v, ensure_ascii=False)
            except Exception:
                out[k] = str(v)
            continue
        if isinstance(v, (str, int, float, bool)):
            if isinstance(v, str):
                out[k] = v if len(v) <= 2000 else v[:2000] + "..."
            else:
                out[k] = v
            continue
        out[k] = str(v)
    return out

def detect_language(file_path: str):
    _, ext = os.path.splitext(file_path.lower())
    return EXT_TO_LANG.get(ext, None)

def count_tokens_simple(text: str) -> int:
    if not text:
        return 0
    return len(text.split())

# ========= LLM helpers ==========
def summarize_text_for_node(text: str, max_len: int = 500) -> str:

    if not text:
        return ""
    prompt = f"Tóm tắt ngắn gọn chức năng của đoạn code sau (2-4 câu ngắn):\n\n{text}"
    if llm is None:
        return short_str(text, max_len)
    try:
        res = llm.complete(prompt)
        s = getattr(res, "text", "") or str(res)
        return short_str(s.strip(), max_len)
    except Exception as e:
        print(f"Warning: summarize_text_for_node failed: {e}")
        return short_str(text, max_len)

def extract_keywords_for_node(text: str, max_keywords: int = 5) -> str:
    """
    Trích xuất từ khóa bằng LLM, nếu LLM không có thì fallback lấy tokens.
    """
    if not text:
        return ""
    prompt = (
        "Trích xuất 3-7 từ khóa quan trọng từ đoạn code sau, trả về danh sách phân tách bằng dấu phẩy:\n\n"
        f"{text}\n\nCác từ khóa chỉ là từ/biểu thức ngắn."
    )
    if llm is None:
        tokens = [t for t in text.replace("(", " ").replace(")", " ").split() if len(t) > 2]
        return ", ".join(tokens[:max_keywords])
    try:
        res = llm.complete(prompt)
        raw = getattr(res, "text", "") or str(res)
        kws = [k.strip() for k in raw.split(",") if k.strip()]
        return ", ".join(kws[:max_keywords])
    except Exception as e:
        print(f"Warning: extract_keywords_for_node failed: {e}")
        tokens = [t for t in text.replace("(", " ").replace(")", " ").split() if len(t) > 2]
        return ", ".join(tokens[:max_keywords])

# ========= Chunking ==========
def chunk_code(file_path: str) -> List[BaseNode]:
    lang = detect_language(file_path)
    if not lang:
        print("Not a supported code file, skipping.")
        return []

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            code_text = f.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return []

    doc = LlamaDocument(text=code_text, metadata={"source": os.path.basename(file_path)})
    splitter = CodeSplitter(language=lang, chunk_lines=10, chunk_lines_overlap=1, max_chars=1000)

    try:
        nodes = splitter.get_nodes_from_documents([doc])
    except Exception as e:
        print(f"Error during splitting: {e}")
        nodes = []

    print(f"Chunked: {len(nodes)} nodes from file {os.path.basename(file_path)}")
    return nodes

# ========= Metadata enrichment ==========
def enrich_and_clean_nodes(nodes: List[BaseNode], doc_id: str, file_path: str) -> List[BaseNode]:
    filename = os.path.basename(file_path)
    final_nodes = []

    for n in nodes:
        # ensure id_
        try:
            if getattr(n, "id_", None) is None:
                n.id_ = str(uuid.uuid4())
        except Exception:
            pass

        meta = dict(n.metadata or {})
        meta.update({
            "node_id": getattr(n, "id_", str(uuid.uuid4())),
            "root_id_doc": doc_id,
            "source": filename,
        })

        try:
            content = getattr(n, "text", None) or (getattr(n, "get_content", None) and n.get_content()) or ""
            if callable(content):
                content = content()
        except Exception:
            content = ""

        meta["n_tokens"] = count_tokens_simple(content)

        # summary & keywords (we store summary_short in metadata)
        summary = summarize_text_for_node(content, max_len=300)
        keywords = extract_keywords_for_node(content, max_keywords=5)

        meta["summary_short"] = summary
        meta["keywords"] = keywords

        # clean metadata to be safe for Chroma
        clean_meta = clean_metadata_dict(meta)
        n.metadata = clean_meta

        # store full content summary_text separately on node for summary-index flow if needed
        try:
            setattr(n, "_full_text_for_summary", content)
        except Exception:
            pass

        final_nodes.append(n)

    return final_nodes

# ========= Summary flow (mimic PDF style) ==========
def generate_summary_documents_for_summaryindex(nodes: List[BaseNode], llm_instance) -> List[LlamaDocument]:
    summarized_docs = []

    print("\nĐang chuẩn bị documents cho SummaryIndex (kiểu PDF)...")
    for i, n in enumerate(nodes, 1):
        try:
            text = getattr(n, "_full_text_for_summary", None)
            if not text:
                # fallback to node.text
                text = getattr(n, "text", "") or ""
        except Exception:
            text = getattr(n, "text", "") or ""

        content = text.strip()
        if not content:
            continue

        # Use the already-computed summary_short in metadata if present
        summary_short = (n.metadata or {}).get("summary_short", "")
        if not summary_short and llm_instance is not None:
            # generate one more time (best-effort)
            try:
                prompt = f"Tóm tắt nội dung sau thành 3-5 câu ngắn gọn, giữ ý chính:\n\n{content}"
                summary_short = getattr(llm_instance.complete(prompt), "text", "") or ""
                summary_short = summary_short.strip()[:500].replace("\n", " ")
            except Exception as e:
                print(f"Warning: fallback summary generation failed for node {i}: {e}")
                summary_short = content[:500].replace("\n", " ")

        # Build minimal metadata similar to your PDF script
        doc_meta = {
            "source": n.metadata.get("source", ""),
            "root_id_doc": n.metadata.get("root_id_doc", ""),
            "node_id": str(uuid.uuid4()),
            "summary_short": summary_short
        }


        doc = LlamaDocument(text=content, metadata=clean_metadata_dict(doc_meta))
        summarized_docs.append(doc)
        print(f"Prepared summary doc {i} (source={doc_meta.get('source')})")

    print(f"Total summary documents prepared: {len(summarized_docs)}")
    return summarized_docs

def save_summary_index(doc_id: str, nodes: List[BaseNode], embed_model_instance, llm_instance):

    persist_path = os.path.join(SUMMARY_INDEX_DIR, doc_id)
    os.makedirs(persist_path, exist_ok=True)

    summarized_docs = generate_summary_documents_for_summaryindex(nodes, llm_instance)
    if not summarized_docs:
        print("No summary documents to index; skipping SummaryIndex save.")
        return
    try:
        Settings.llm = llm_instance
        Settings.embed_model = embed_model_instance
    except Exception:
        pass

    try:
        index = SummaryIndex.from_documents(summarized_docs, embed_model=embed_model_instance)
        index.storage_context.persist(persist_dir=persist_path)
        print(f"SummaryIndex saved → {persist_path}")
    except Exception as e:
        print(f"Error saving SummaryIndex: {e}")
        raise


# ========= Save to Chroma (vectorstore) ==========
def save_vectorstore(doc_id: str, nodes: List[BaseNode]):

    os.makedirs(PERSIST_DIR, exist_ok=True)
    try:
        db = chromadb.PersistentClient(path=PERSIST_DIR)
    except Exception as e:
        print(f"Error initializing chroma PersistentClient: {e}")
        raise

    try:
        collection = db.get_or_create_collection(CHROMA_COLLECTION)
    except Exception as e:
        print(f"Error getting/creating collection {CHROMA_COLLECTION}: {e}")
        raise

    vector_store = ChromaVectorStore(chroma_collection=collection)

    nodes_with_emb = []
    for n in nodes:
        try:
            text = getattr(n, "_full_text_for_summary", None) or getattr(n, "text", "") or ""
            if callable(text):
                text = text()
        except Exception:
            text = getattr(n, "text", "") or ""

        text = (text or "").strip()
        if len(text) < 5:
            n.embedding = None
            continue

        emb = None
        if embed_model is not None:
            try:
                emb = embed_model.get_text_embedding(text)
            except Exception as e:
                print(f"Warning: embedding failed for node {getattr(n,'id_',None)}: {e}")
                emb = None

        if emb is None:
            emb = [0.0] * EMBED_DIMS

        try:
            n.embedding = emb
        except Exception:
            try:
                n.embedding_ = emb
            except Exception:
                pass

        n.metadata = n.metadata or {}
        n.metadata["root_id_doc"] = doc_id
        n.metadata = clean_metadata_dict(n.metadata)

        nodes_with_emb.append(n)

    if not nodes_with_emb:
        raise RuntimeError("No node has embedding; aborting vectorstore save.")

    try:
        vector_store.add(nodes_with_emb)
        print(f"VectorStore saved {len(nodes_with_emb)} nodes into collection {CHROMA_COLLECTION}")
    except Exception as e:
        print(f"Error saving to vectorstore: {e}")
        raise

# ========= Main ==========
def main():
    if len(sys.argv) < 3:
        print("Usage: python indexing_code_splitter.py <file_path> <doc_id>")
        sys.exit(1)

    file_path = sys.argv[1]
    doc_id = sys.argv[2]

    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        sys.exit(1)

    print("=======================================")
    print("INDEXING CODE FILE")
    print("File:", file_path)
    print("DOC_ID:", doc_id)
    print("=======================================")

    # 1) chunk code
    nodes = chunk_code(file_path)
    if not nodes:
        print("No nodes created; exiting.")
        sys.exit(0)

    # 2) enrich metadata
    nodes = enrich_and_clean_nodes(nodes, doc_id=doc_id, file_path=file_path)

    # 3) save summary index (PDF-style)
    try:
        save_summary_index(doc_id, nodes, embed_model, llm)
    except Exception as e:
        print(f"Warning: save_summary_index failed: {e}")

    # 4) save vectorstore
    try:
        save_vectorstore(doc_id, nodes)
    except Exception as e:
        print(f"Error during save_vectorstore: {e}")
        raise

    print("\nDONE: code indexed (summary + vectorstore)")

if __name__ == "__main__":
    main()
