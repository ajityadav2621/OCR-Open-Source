import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")
OLLAMA_HOST    = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL", "llava")

ENGINE_PRIORITY = os.getenv("ENGINE_PRIORITY", "gemini,groq,ollama").split(",")

MAX_IMAGE_SIZE = (1024, 1024)
OUTPUT_DIR     = "output/results"