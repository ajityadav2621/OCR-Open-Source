from config import ENGINE_PRIORITY
from extractor.engines import gemini_engine
# from extractor.engines import groq_engine      # uncomment to enable
# from extractor.engines import ollama_engine    # uncomment to enable
from utils.logger import logger

ENGINE_MAP = {
    "gemini": gemini_engine,
    # "groq":   groq_engine,    # uncomment to enable
    # "ollama": ollama_engine,  # uncomment to enable
}

def extract_with_fallback(b64: str, media_type: str, pil_image) -> tuple:
    active_engines = [e.strip() for e in ENGINE_PRIORITY if e.strip() in ENGINE_MAP]

    if not active_engines:
        raise RuntimeError("No valid engines configured in ENGINE_PRIORITY (.env)")

    errors = []
    for name in active_engines:
        engine = ENGINE_MAP[name]
        try:
            result = engine.run(b64, media_type, pil_image)
            logger.info(f"[✓] Success with engine: {name.upper()}")
            return result, name
        except Exception as e:
            logger.warning(f"[✗] {name.upper()} failed: {e}")
            errors.append(f"{name}: {e}")

    raise RuntimeError(
        "All configured engines failed:\n" + "\n".join(errors)
    )