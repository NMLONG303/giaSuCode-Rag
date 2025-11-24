import os
from dotenv import load_dotenv
from llama_index.llms.groq import Groq
from llama_index.core import Settings

# Load env
load_dotenv()

# API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8080")

if not GROQ_API_KEY:
    raise ValueError("Thiếu GROQ_API_KEY trong .env!")

# LLM config
Settings.llm = Groq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY)

AI_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(AI_ENGINE_DIR, "../../rag_log.txt")
