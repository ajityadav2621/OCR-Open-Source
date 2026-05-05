import os
from dotenv import load_dotenv

load_dotenv()

# Multiple keys supported — comma-separated
GROQ_API_KEYS   = [k.strip() for k in os.getenv("GROQ_API_KEY", "").split(",") if k.strip()]
GEMINI_API_KEYS = [k.strip() for k in os.getenv("GEMINI_API_KEY", "").split(",") if k.strip()]

# Legacy single-key compat
GROQ_API_KEY   = GROQ_API_KEYS[0] if GROQ_API_KEYS else ""
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else ""

OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llava")

ENGINE_PRIORITY = os.getenv("ENGINE_PRIORITY", "groq,gemini,ollama").split(",")

MAX_IMAGE_SIZE = (1024, 1024)
OUTPUT_DIR     = "output/results"

# Proactive switch threshold — if remaining tokens on a key drop
# below this value, we stop using it and move to the next key
# before getting a 429. 500 covers ~0.5 requests of buffer.
TOKEN_SAFETY_THRESHOLD = int(os.getenv("TOKEN_SAFETY_THRESHOLD", "500"))
