# import base64
# from google import genai
# from google.genai import types
# from config import GEMINI_API_KEY
# from extractor.engines import EXTRACTION_PROMPT
# from utils.logger import logger

# def run(b64: str, media_type: str, pil_image=None) -> str:
#     if not GEMINI_API_KEY:
#         raise ValueError("GEMINI_API_KEY not set in .env")

#     client = genai.Client(api_key=GEMINI_API_KEY)
#     logger.info("[Gemini] Sending request...")

#     image_bytes = base64.b64decode(b64)

#     response = client.models.generate_content(
#         model="gemini-2.0-flash",
#         contents=[
#             types.Part.from_bytes(data=image_bytes, mime_type=media_type),
#             types.Part.from_text(text=EXTRACTION_PROMPT),
#         ]
#     )
#     return response.text

# import base64
# from google import genai
# from google.genai import types
# from config import GEMINI_API_KEY
# from extractor.engines import EXTRACTION_PROMPT
# from utils.logger import logger

# def run(b64: str, media_type: str, pil_image=None) -> str:
#     if not GEMINI_API_KEY:
#         raise ValueError("GEMINI_API_KEY not set in .env")

#     client = genai.Client(api_key=GEMINI_API_KEY)
#     logger.info("[Gemini] Sending request...")

#     image_bytes = base64.b64decode(b64)

#     response = client.models.generate_content(
#         model="gemini-2.5-flash",
#         contents=[
#             types.Part.from_bytes(data=image_bytes, mime_type=media_type),
#             types.Part.from_text(text=EXTRACTION_PROMPT),
#         ]
#     )
#     return response.text

import base64
from google import genai
from google.genai import types
from extractor.engines import EXTRACTION_PROMPT
from utils.logger import logger


def run(b64: str, media_type: str, pil_image=None, api_key: str = None) -> tuple:
    """
    Returns: (raw_text: str, headers: dict)
    Gemini doesn't expose token-remaining headers, so headers is empty.
    Fallback stays reactive (429-based) for Gemini.
    """
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set")

    client = genai.Client(api_key=api_key)
    logger.info("[Gemini] Sending request...")

    image_bytes = base64.b64decode(b64)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=media_type),
            types.Part.from_text(text=EXTRACTION_PROMPT),
        ]
    )

    logger.info(f"[Gemini RAW RESPONSE]:\n{response.text}")

    # Gemini has no token-remaining headers — return empty dict
    return response.text, {}
