import json, re
from models.cylinder_data import CylinderData
from utils.logger import logger

def parse_response(raw_text: str, source_image: str = "", engine: str = "") -> CylinderData:
    try:
        # Strip markdown fences if present
        clean = raw_text.strip()
        clean = re.sub(r"^```[a-z]*\n?", "", clean)
        clean = re.sub(r"\n?```$", "", clean)
        clean = clean.strip()

        # Extract JSON object if buried in text
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if match:
            clean = match.group(0)

        data = json.loads(clean)
        data["source_image"] = source_image
        data["engine_used"]  = engine
        return CylinderData(**data)

    except Exception as e:
        logger.error(f"Parse error: {e} | Raw snippet: {raw_text[:300]}")
        return CylinderData(
            raw_text=raw_text,
            source_image=source_image,
            engine_used=engine,
            confidence_notes=f"Parse failed: {e}"
        )