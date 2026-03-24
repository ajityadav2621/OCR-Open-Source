import requests, json
from config import OLLAMA_HOST, OLLAMA_MODEL
from extractor.engines import EXTRACTION_PROMPT
from utils.logger import logger

def is_ollama_running() -> bool:
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False

def run(b64: str, media_type: str, pil_image=None) -> str:
    if not is_ollama_running():
        raise ConnectionError(
            "Ollama not running. Start it with: ollama serve\n"
            "Then pull model: ollama pull llava"
        )

    logger.info(f"[Ollama] Sending to local {OLLAMA_MODEL}...")
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": EXTRACTION_PROMPT,
        "images": [b64],
        "stream": False
    }
    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json=payload,
        timeout=120
    )
    response.raise_for_status()
    return response.json().get("response", "")