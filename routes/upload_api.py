from fastapi import APIRouter
from pydantic import BaseModel
from config.logging_utils import log
from config.settings import BACKEND_URL
from retriever import retriever_manager, llm
import re, json, requests
from dotenv import load_dotenv
import subprocess
import os


router = APIRouter()

class UploadRequest(BaseModel):
    doc_id: str
    file_path: str
load_dotenv()
AI_ENGINE_DIR = r"D:\khoaLuan\giaSuApp\ai-engine\src"
LOG_PATH = os.path.join(AI_ENGINE_DIR, "rag_log.txt")
INDEXING_CODE_PATH = os.path.join(AI_ENGINE_DIR, "indexing_code_splitter.py")
INDEXING_SUMMARY_PATH = os.path.join(AI_ENGINE_DIR, "indexing_summary.py")
INDEXING_VECTOR_PATH = os.path.join(AI_ENGINE_DIR, "indexing_vectorstore.py")
# Định nghĩa extension cho từng ngôn ngữ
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

def detect_programming_lang(file_path: str):
    _, ext = os.path.splitext(file_path.lower())
    return EXT_TO_LANG.get(ext, None)

@router.post("/upload")
async def upload_and_index(req: UploadRequest):
    doc_id = req.doc_id
    file_path = req.file_path
    log(f"Nhận yêu cầu upload doc_id='{doc_id}', file='{file_path}'")

    try:
        # ---- Kiểm tra xem có phải file code không ----
        lang = detect_programming_lang(file_path)

        if lang:
            # ---- Xử lý code ----
            log(f"Detected code file ({lang}), chạy indexing_code_splitter.py")
            result_code = subprocess.run(
                ["python", INDEXING_CODE_PATH, file_path, doc_id],
                cwd=AI_ENGINE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace"
            )
            log(f"[CODE INDEX STDOUT]\n{result_code.stdout}")
            if result_code.returncode != 0:
                log(f"[CODE INDEX ERROR]\n{result_code.stderr}")
                raise Exception(result_code.stderr)

            retriever_manager.reload_index(doc_id)
            log(f"✅ Index code và reload {doc_id} thành công")
            return {"status": "success", "message": f"Index code và reload {doc_id} thành công"}

        else:
        # Bước 1: Tạo Summary Index
            result1 = subprocess.run(
                ["python", INDEXING_SUMMARY_PATH, file_path, doc_id],
                cwd=AI_ENGINE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace"
            )
            log(f"indexing_summary.py stdout:\n{result1.stdout}")
            if result1.returncode != 0:
                log(f"indexing_summary.py lỗi:\n{result1.stderr}")
                raise Exception(result1.stderr)

            # Bước 2: Tạo VectorStore Index
            result2 = subprocess.run(
                ["python", INDEXING_VECTOR_PATH, file_path, doc_id],
                cwd=AI_ENGINE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace"
            )
            log(f"indexing_vectorstore.py stdout:\n{result2.stdout}")
            if result2.returncode != 0:
                log(f"indexing_vectorstore.py lỗi:\n{result2.stderr}")
                raise Exception(result2.stderr)

            # Bước 3: Reload retriever
            retriever_manager.reload_index(doc_id)
            log(f"Đã index và reload {doc_id} thành công!")

            return {"status": "success", "message": f"Đã index và reload {doc_id} thành công!"}

    except Exception as e:
        log(f"Lỗi upload_and_index: {e}")
        return {"status": "error", "message": str(e)}
