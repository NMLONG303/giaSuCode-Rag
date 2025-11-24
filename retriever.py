# retriever.py
import os
import chromadb
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SummaryIndex, StorageContext, load_index_from_storage
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter
import sys
from llama_index.core.response_synthesizers import get_response_synthesizer
sys.stdout.reconfigure(encoding='utf-8')
# ===================================================
#Cấu hình môi trường
# ===================================================
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_DIR = "./chroma_db"
CHROMA_COLLECTION = "document_rag"
SUMMARY_INDEX_DIR = "./summary_index"

# ===================================================
# Khởi tạo mô hình
# ===================================================
llm = Groq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY)
embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)

# ===================================================
# Lớp quản lý retriever toàn cục
# ===================================================


class RetrieverManager:
    _instance = None

    def __init__(self):
        if RetrieverManager._instance is not None:
            raise Exception("RetrieverManager đã được khởi tạo rồi!")
        RetrieverManager._instance = self
        os.makedirs(SUMMARY_INDEX_DIR, exist_ok=True)
        os.makedirs(PERSIST_DIR, exist_ok=True)
        print("Đang load VectorStore từ Chroma...")

        db = chromadb.PersistentClient(path=PERSIST_DIR)
        collection = db.get_or_create_collection(CHROMA_COLLECTION)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self.source_synthesizer = get_response_synthesizer(
            llm=llm,
            response_mode="compact",
            verbose=True
        )

        self.vector_index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=embed_model,
            response_synthesizer=self.source_synthesizer

        )

        print("Đang load tất cả SummaryIndex...")
        self.summary_indexes = {}
        for doc_id in os.listdir(SUMMARY_INDEX_DIR):
            doc_path = os.path.join(SUMMARY_INDEX_DIR, doc_id)
            if os.path.isdir(doc_path):
                try:
                    idx = load_index_from_storage(StorageContext.from_defaults(persist_dir=doc_path))
                    # Gán synth không nguồn vào summary index
                    idx._response_synthesizer = self.source_synthesizer
                    self.summary_indexes[doc_id] = idx
                    print(f"Loaded SummaryIndex: {doc_id}")
                except Exception as e:
                    print(f"Không thể load summary index {doc_id}: {e}")

        print(f"Tổng cộng {len(self.summary_indexes)} summary index được load.")


    @staticmethod
    def get_instance():
        if RetrieverManager._instance is None:
            RetrieverManager()
        return RetrieverManager._instance

    def get_vector_retriever(self, doc_id: str, top_k: int = 5):
        filters = MetadataFilters(
            filters=[
                MetadataFilter(
                    key="root_id_doc",
                    value=doc_id
                )
            ]
        )

        retriever = self.vector_index.as_retriever(
            similarity_top_k=top_k,
            filters=filters
        )
        return retriever


    
    def get_summary_index(self, doc_id: str):
        """Lấy SummaryIndex của 1 tài liệu cụ thể"""
        return self.summary_indexes.get(doc_id, None)
    def reload_index(self, doc_id: str):
        """Reload lại summary + vectorstore cho doc_id sau khi indexing"""
        print(f" Reload index cho doc_id={doc_id}")

        # Reload SummaryIndex nếu có
        doc_path = os.path.join(SUMMARY_INDEX_DIR, doc_id)
        if os.path.isdir(doc_path):
            try:
                idx = load_index_from_storage(StorageContext.from_defaults(persist_dir=doc_path))
                self.summary_indexes[doc_id] = idx
                print(f"SummaryIndex {doc_id} đã reload thành công!")
            except Exception as e:
                print(f"Không thể reload summary index {doc_id}: {e}")

        # Reload VectorStore (toàn bộ Chroma)
        try:
            db = chromadb.PersistentClient(path=PERSIST_DIR)
            collection = db.get_or_create_collection(CHROMA_COLLECTION)
            vector_store = ChromaVectorStore(chroma_collection=collection)
            self.vector_index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model,response_synthesizer=self.source_synthesizer)
            print("VectorStore đã reload thành công!")
        except Exception as e:
            print(f"Lỗi khi reload VectorStore: {e}")

# ===================================================
# Tạo thể hiện toàn cục
# ===================================================
retriever_manager = RetrieverManager.get_instance()
