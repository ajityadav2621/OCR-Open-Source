import base64
from groq import Groq
from config import GROQ_API_KEY
from extractor.engines import EXTRACTION_PROMPT
from utils.logger import logger

def run(b64: str, media_type: str, pil_image=None) -> str:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not set in .env")

    client = Groq(api_key=GROQ_API_KEY)
    logger.info("[Groq] Sending request (Llama-4-Scout Vision)...")

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{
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
        }],
        max_tokens=1000,
    )

    raw = response.choices[0].message.content

    # ── TEMPORARY DEBUG ──────────────────────────────────────────
    logger.info(f"[Groq FINISH REASON]: {response.choices[0].finish_reason}")
    logger.info(f"[Groq USAGE]: {response.usage}")
    logger.info(f"[Groq RAW RESPONSE]:\n{raw}")
    # ─────────────────────────────────────────────────────────────

    return raw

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