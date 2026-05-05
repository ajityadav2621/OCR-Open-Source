import base64
import httpx
from groq import Groq
from extractor.engines import EXTRACTION_PROMPT
from utils.logger import logger


def run(b64: str, media_type: str, pil_image=None, api_key: str = None) -> tuple:
    """
    Returns: (raw_text: str, headers: dict)
    Headers contain x-ratelimit-remaining-tokens etc. for KeyPool tracking.
    """
    if not api_key:
        raise ValueError("GROQ_API_KEY not set")

    # Use httpx directly so we can read response headers
    payload = {
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
        "max_tokens": 1000,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{b64}"}
                },
                {
                    "type": "text",
                    "text": EXTRACTION_PROMPT
                }
            ]
        }]
    }

    with httpx.Client(timeout=60) as client:
        response = client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )

    # Surface rate-limit as exception (KeyPool will catch it)
    if response.status_code == 429:
        raise Exception(f"rate limit: HTTP 429 — {response.text[:200]}")

    response.raise_for_status()

    data        = response.json()
    raw_text    = data["choices"][0]["message"]["content"]
    finish      = data["choices"][0]["finish_reason"]
    usage       = data.get("usage", {})

    logger.info(f"[Groq FINISH REASON]: {finish}")
    logger.info(f"[Groq USAGE]: {usage}")
    logger.info(f"[Groq RAW RESPONSE]:\n{raw_text}")

    # Return headers alongside text so KeyPool can update token stats
    return raw_text, dict(response.headers)


# import base64
# from groq import Groq
# from config import GROQ_API_KEY
# from extractor.engines import EXTRACTION_PROMPT
# from utils.logger import logger

# def run(b64: str, media_type: str, pil_image=None) -> str:
#     if not GROQ_API_KEY:
#         raise ValueError("GROQ_API_KEY not set in .env")

#     client = Groq(api_key=GROQ_API_KEY)
#     logger.info("[Groq] Sending request (Llama-4-Scout Vision)...")

#     response = client.chat.completions.create(
#         model="meta-llama/llama-4-scout-17b-16e-instruct",
#         messages=[{
#             "role": "user",
#             "content": [
#                 {
#                     "type": "image_url",
#                     "image_url": {"url": f"data:{media_type};base64,{b64}"}
#                 },
#                 {
#                     "type": "text",
#                     "text": EXTRACTION_PROMPT
#                 }
#             ]
#         }],
#         max_tokens=1000,
#     )

#     raw = response.choices[0].message.content

#     # ── TEMPORARY DEBUG ──────────────────────────────────────────
#     logger.info(f"[Groq FINISH REASON]: {response.choices[0].finish_reason}")
#     logger.info(f"[Groq USAGE]: {response.usage}")
#     logger.info(f"[Groq RAW RESPONSE]:\n{raw}")
#     # ─────────────────────────────────────────────────────────────

#     return raw

# def run(b64: str, media_type: str, pil_image=None) -> str:
#     if not GROQ_API_KEY:
#         raise ValueError("GROQ_API_KEY not set in .env")

#     client = Groq(api_key=GROQ_API_KEY)
#     logger.info("[Groq] Sending request (Llama-4-Scout Vision)...")

#     response = client.chat.completions.create(
#         model="meta-llama/llama-4-scout-17b-16e-instruct",
#         messages=[{
#             "role": "user",
#             "content": [
#                 {
#                     "type": "image_url",
#                     "image_url": {"url": f"data:{media_type};base64,{b64}"}
#                 },
#                 {
#                     "type": "text",
#                     "text": EXTRACTION_PROMPT
#                 }
#             ]
#         }],
#         max_tokens=1000,
#     )
#     return response.choices[0].message.content