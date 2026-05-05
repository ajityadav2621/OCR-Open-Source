"""
Smart fallback router — proactive multi-key pool per engine.

Flow per request:
  1. Pick next available key from current engine pool
     (available = not exhausted AND remaining_tokens >= threshold)
  2. Send request → update key stats from response headers
  3. If key goes below threshold → marked exhausted proactively,
     next request automatically uses the next key
  4. On hard 429 → mark key exhausted immediately
  5. When all keys of an engine are exhausted → move to next engine
  6. When all engines exhausted → raise RuntimeError

Groq  → proactive switching via x-ratelimit-remaining-tokens header
Gemini → reactive only (no token-remaining headers exposed)
"""

from config import ENGINE_PRIORITY, GROQ_API_KEYS, GEMINI_API_KEYS
from extractor.key_pool import KeyPool
from extractor.engines import groq_engine, gemini_engine
from utils.logger import logger

# One KeyPool per engine
_pools: dict[str, KeyPool] = {
    "groq":   KeyPool("groq",   GROQ_API_KEYS),
    "gemini": KeyPool("gemini", GEMINI_API_KEYS),
}

_ENGINE_MODULES = {
    "groq":   groq_engine,
    "gemini": gemini_engine,
}

# ── Rate-limit detection ──────────────────────────────────────────

_RATE_LIMIT_PHRASES = (
    "rate limit", "ratelimit", "quota", "resource exhausted",
    "too many requests", "tokens per", "requests per",
    "exceeded", "limit exceeded", "429",
)

def _is_rate_limit(exc: Exception) -> bool:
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
    status = getattr(exc, "status_code", None) or getattr(exc, "response", None)
    if status == 429:
        return True
    if hasattr(status, "status_code") and status.status_code == 429:
        return True
    return any(phrase in str(exc).lower() for phrase in _RATE_LIMIT_PHRASES)

# ── Core router ───────────────────────────────────────────────────

def extract_with_fallback(b64: str, media_type: str, pil_image) -> tuple:
    """
    Returns: (raw_text, engine_name)
    Raises:  RuntimeError when all engines/keys are exhausted.
    """
    active_engines = [e.strip() for e in ENGINE_PRIORITY if e.strip() in _pools]

    if not active_engines:
        raise RuntimeError("No valid engines configured in ENGINE_PRIORITY")

    errors = []

    for engine_name in active_engines:
        pool   = _pools[engine_name]
        module = _ENGINE_MODULES[engine_name]

        if not pool.stats:
            logger.warning(f"[~] {engine_name.upper()} — no API keys configured")
            errors.append(f"{engine_name}: no keys configured")
            continue

        # Keep trying keys within this engine until pool is exhausted
        while True:
            key_stats = pool.next_available()

            if key_stats is None:                 
                logger.warning(
                    f"[~] All keys for {engine_name.upper()} exhausted "
                    f"— moving to next engine"
                )
                break  # try next engine

            logger.info(
                f"[→] Trying {engine_name.upper()} {key_stats.label} "
                f"(remaining_tokens={key_stats.remaining_tokens})"
            )

            try:
                raw_text, headers = module.run(
                    b64, media_type, pil_image,
                    api_key=key_stats.key
                )

                # Update token stats from response headers (Groq only)
                if headers:
                    key_stats.update_from_headers(headers)

                logger.info(f"[✓] Success — {engine_name.upper()} {key_stats.label}")
                return raw_text, engine_name

            except Exception as exc:
                if _is_rate_limit(exc):
                    key_stats.mark_rate_limited(str(exc))
                    errors.append(f"{engine_name}/{key_stats.label}: rate-limited")
                    # loop continues → picks next key in same engine
                else:
                    logger.warning(
                        f"[✗] {engine_name.upper()} {key_stats.label} "
                        f"non-rate-limit error: {exc}"
                    )
                    errors.append(f"{engine_name}/{key_stats.label}: {exc}")
                    break  # non-rate-limit error → skip to next engine

    raise RuntimeError(
        "All engines and keys failed or are exhausted:\n" +
        "\n".join(f"  • {e}" for e in errors)
    )

# ── Status & reset ────────────────────────────────────────────────

def get_engine_status() -> dict:
    """For the /health endpoint."""
    active = [e.strip() for e in ENGINE_PRIORITY if e.strip() in _pools]
    return {name: _pools[name].status() for name in active}


def reset_exhausted(engine_name: str = None):
    """Reset one engine's keys or all engines."""
    if engine_name:
        if engine_name in _pools:
            _pools[engine_name].reset_all()
            logger.info(f"[reset] All keys for {engine_name.upper()} reset")
    else:
        for pool in _pools.values():
            pool.reset_all()
        logger.info("[reset] All engine keys reset")
