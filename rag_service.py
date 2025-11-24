import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from config.logging_utils import log
from routes import query_api, quiz_feedback_api, upload_api, summary_slide_api, mindmap_api,quiz_api

app = FastAPI(title="RAG Retriever Service", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Đăng ký router
app.include_router(query_api.router)
app.include_router(upload_api.router)
app.include_router(summary_slide_api.router)
app.include_router(mindmap_api.router)
app.include_router(quiz_api.router)
app.include_router(quiz_feedback_api.router)

@app.get("/health")
async def health_check():
    log("HEALTH OK")
    return {"status": "ok"}

if __name__ == "__main__":
    log("🚀 Chạy RAG Service...")
    uvicorn.run("rag_service:app", host="0.0.0.0", port=8000, reload=True)
