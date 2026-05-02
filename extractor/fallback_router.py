"""
Smart fallback router — Groq first, auto-switches on rate-limit/quota exhaustion.

Priority (default): groq → gemini → ollama

How it works:
  1. Try engines in ENGINE_PRIORITY order.
  2. On a RATE-LIMIT / QUOTA error → mark engine as exhausted for this
     process lifetime and immediately try the next one (no retry wait).
  3. On any other transient error → log and fall through.
  4. If all engines are exhausted or failed → raise RuntimeError.

Rate-limit signals detected:
  - HTTP 429 (Too Many Requests)
  - groq.RateLimitError / groq._exceptions.RateLimitError
  - google.api_core.exceptions.ResourceExhausted
  - message contains "rate limit", "quota", "resource exhausted",
    "too many requests", "tokens per", "requests per"
"""

from config import ENGINE_PRIORITY
from extractor.engines import gemini_engine, groq_engine
# from extractor.engines import ollama_engine   # uncomment to enable
from utils.logger import logger

ENGINE_MAP = {
    "gemini": gemini_engine,
    "groq":   groq_engine,
    # "ollama": ollama_engine,
}

# Engines marked exhausted (rate-limited) survive for the process lifetime.
_exhausted: set = set()

_RATE_LIMIT_PHRASES = (
    "rate limit",
    "ratelimit",
    "quota",
    "resource exhausted",
    "too many requests",
    "tokens per",
    "requests per",
    "exceeded",
    "limit exceeded",
)

def _is_rate_limit(exc: Exception) -> bool:
    """Return True if exc signals a rate-limit / quota-exhaustion."""
    try:
        import groq as _groq
        if isinstance(exc, _groq.RateLimitError):
            return True
    except ImportError:
        pass

    try:
        from google.api_core import exceptions as _gexc
        if isinstance(exc, _gexc.ResourceExhausted):
            return True
    except ImportError:
        pass

    # HTTP 429 surfaced via httpx / requests
    status = getattr(exc, "status_code", None) or getattr(exc, "response", None)
    if status == 429:
        return True
    if hasattr(status, "status_code") and status.status_code == 429:
        return True

    # Message-based heuristic
    msg = str(exc).lower()
    return any(phrase in msg for phrase in _RATE_LIMIT_PHRASES)


def extract_with_fallback(b64: str, media_type: str, pil_image) -> tuple:
    """
    Try each engine in ENGINE_PRIORITY order.
    Returns: (raw_result, engine_name_used)
    Raises:  RuntimeError when all engines fail / are exhausted.
    """
    active = [e.strip() for e in ENGINE_PRIORITY if e.strip() in ENGINE_MAP]

    if not active:
        raise RuntimeError("No valid engines configured in ENGINE_PRIORITY (.env)")

    errors = []

    for name in active:
        if name in _exhausted:
            logger.warning(f"[~] Skipping {name.upper()} — marked exhausted (rate-limited)")
            errors.append(f"{name}: skipped (rate-limited / quota exhausted)")
            continue

        engine = ENGINE_MAP[name]
        try:
            logger.info(f"[→] Trying engine: {name.upper()}")
            result = engine.run(b64, media_type, pil_image)
            logger.info(f"[✓] Success with engine: {name.upper()}")
            return result, name

        except Exception as exc:
            if _is_rate_limit(exc):
                logger.warning(
                    f"[✗] {name.upper()} rate-limited / quota exhausted — "
                    f"marking exhausted, switching to next engine. Detail: {exc}"
                )
                _exhausted.add(name)
                errors.append(f"{name}: rate-limited ({exc})")
            else:
                logger.warning(f"[✗] {name.upper()} failed: {exc}")
                errors.append(f"{name}: {exc}")

    raise RuntimeError(
        "All configured engines failed or are exhausted:\n" +
        "\n".join(f"  • {e}" for e in errors)
    )


def get_engine_status() -> dict:
    """Return current status of every configured engine. For /health endpoint."""
    active = [e.strip() for e in ENGINE_PRIORITY if e.strip() in ENGINE_MAP]
    return {
        name: ("exhausted" if name in _exhausted else "available")
        for name in active
    }


def reset_exhausted(name: str = None):
    """Manually un-exhaust an engine (or all if name=None)."""
    if name:
        _exhausted.discard(name)
        logger.info(f"[reset] {name.upper()} marked available again")
    else:
        _exhausted.clear()
        logger.info("[reset] All engines marked available again")
