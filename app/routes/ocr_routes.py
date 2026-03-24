import os
import uuid
from pathlib import Path
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename

from extractor.image_processor import get_processed_image
from extractor.fallback_router import extract_with_fallback
from extractor.parser import parse_response
from utils.file_handler import save_result_json
from utils.logger import logger

ocr_bp = Blueprint("ocr", __name__)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
UPLOAD_FOLDER = "output/uploads"
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10MB

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─── Health Check ────────────────────────────────────────────────
@ocr_bp.route("/health", methods=["GET"])
def health():
    """Check if API is running."""
    return jsonify({
        "success": True,
        "status": "running",
        "version": "1.0.0",
        "engines_available": ["gemini"]
    }), 200


# ─── Single Image OCR ─────────────────────────────────────────────
@ocr_bp.route("/extract", methods=["POST"])
def extract():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image file provided. Use key 'image'"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"File type not allowed. Supported: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        engine = request.form.get("engine", None)
        b64, media_type, pil_img = get_processed_image(filepath)

        if engine:
            from config import ENGINE_PRIORITY
            ENGINE_PRIORITY.clear()
            ENGINE_PRIORITY.insert(0, engine)

        raw, engine_used = extract_with_fallback(b64, media_type, pil_img)
        result = parse_response(raw, source_image=file.filename, engine=engine_used)
        data   = result.model_dump()

        logger.info(f"Extracted: {data.get('full_id')} via {engine_used}")

        # ✅ Bug 2 fixed — only 4 fields returned
        return jsonify({
            "success":     True,
            "engine_used": engine_used,
            "data": {
                "owner_code":      data.get("owner_code"),
                "cylinder_number": data.get("cylinder_number"),
                "full_id":         data.get("full_id"),
                "gas_type":        data.get("gas_type"),
            }
        }), 200

    except RuntimeError as e:
        return jsonify({"success": False, "error": str(e)}), 503

    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return jsonify({"success": False, "error": "Processing failed", "details": str(e)}), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


# ─── Base64 Image OCR ─────────────────────────────────────────────
@ocr_bp.route("/extract/base64", methods=["POST"])
def extract_base64():
    body = request.get_json()

    if not body or "image" not in body:
        return jsonify({"success": False, "error": "JSON body with 'image' (base64) required"}), 400

    b64        = body.get("image")
    media_type = body.get("media_type", "image/jpeg")
    engine     = body.get("engine", None)

    try:
        import base64, io
        from PIL import Image, ImageEnhance

        image_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img.thumbnail((1024, 1024), Image.LANCZOS)
        img = ImageEnhance.Contrast(img).enhance(1.6)
        img = ImageEnhance.Sharpness(img).enhance(2.0)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        buf.seek(0)
        processed_b64 = base64.b64encode(buf.read()).decode("utf-8")

        if engine:
            from config import ENGINE_PRIORITY
            ENGINE_PRIORITY.clear()
            ENGINE_PRIORITY.insert(0, engine)

        raw, engine_used = extract_with_fallback(processed_b64, media_type, None)
        result = parse_response(raw, source_image="base64_input", engine=engine_used)
        data   = result.model_dump()

        # ✅ Only 4 fields returned
        return jsonify({
            "success":     True,
            "engine_used": engine_used,
            "data": {
                "owner_code":      data.get("owner_code"),
                "cylinder_number": data.get("cylinder_number"),
                "full_id":         data.get("full_id"),
                "gas_type":        data.get("gas_type"),
            }
        }), 200

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─── Batch Folder OCR ─────────────────────────────────────────────
@ocr_bp.route("/extract/batch", methods=["POST"])
def extract_batch():
    if "images" not in request.files:
        return jsonify({"success": False, "error": "No images provided. Use key 'images'"}), 400

    files  = request.files.getlist("images")
    engine = request.form.get("engine", None)

    if not files:
        return jsonify({"success": False, "error": "No files selected"}), 400

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    results  = []
    failures = []

    for file in files:
        if not allowed_file(file.filename):
            failures.append({"file": file.filename, "error": "File type not allowed"})
            continue

        filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        try:
            b64, media_type, pil_img = get_processed_image(filepath)

            if engine:
                from config import ENGINE_PRIORITY
                ENGINE_PRIORITY.clear()
                ENGINE_PRIORITY.insert(0, engine)

            raw, engine_used = extract_with_fallback(b64, media_type, pil_img)
            result = parse_response(raw, source_image=file.filename, engine=engine_used)

            # ✅ Bug 3 fixed — correct indentation
            d = result.model_dump()
            results.append({
                "owner_code":      d.get("owner_code"),
                "cylinder_number": d.get("cylinder_number"),
                "full_id":         d.get("full_id"),
                "gas_type":        d.get("gas_type"),
            })

        except Exception as e:
            failures.append({"file": file.filename, "error": str(e)})

        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

    return jsonify({
        "success":   True,
        "total":     len(files),
        "processed": len(results),
        "failed":    len(failures),
        "results":   results,
        "failures":  failures
    }), 200