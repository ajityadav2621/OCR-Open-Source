import os
import time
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

ALLOWED_EXTENSIONS  = {"jpg", "jpeg", "png", "webp", "bmp"}
UPLOAD_FOLDER       = "output/uploads"    # saved input images live here permanently
MAX_CONTENT_LENGTH  = 10 * 1024 * 1024   # 10 MB


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _build_response_data(data: dict) -> dict:
    return {
        "owner_code":      data.get("owner_code"),
        "cylinder_number": data.get("cylinder_number"),
        "full_id":         data.get("full_id") or data.get("raw_text"),
        "gas_type":        data.get("gas_type"),
    }


def _get_db():
    """Return repository module or None if DB is unavailable."""
    try:
        import db.repository as repo
        return repo
    except Exception:
        return None


def _random_filename(original: str) -> str:
    """Generate a random stored filename preserving the extension."""
    ext = Path(original).suffix.lower() if original else ".jpg"
    return f"{uuid.uuid4().hex}{ext}"


# ─── Health ──────────────────────────────────────────────────────
@ocr_bp.route("/health", methods=["GET"])
def health():
    from extractor.fallback_router import get_engine_status
    from config import ENGINE_PRIORITY
    return jsonify({
        "success":        True,
        "status":         "running",
        "version":        "1.0.0",
        "engine_priority": [e.strip() for e in ENGINE_PRIORITY],
        "engine_status":  get_engine_status(),
    }), 200


@ocr_bp.route("/engines/reset", methods=["POST"])
def reset_engines():
    from extractor.fallback_router import reset_exhausted, get_engine_status
    body   = request.get_json(silent=True) or {}
    reset_exhausted(body.get("engine"))
    return jsonify({"success": True, "engine_status": get_engine_status()}), 200


# ─── Single Image Extract ────────────────────────────────────────
@ocr_bp.route("/extract", methods=["POST"])
def extract():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image file. Use key 'image'"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"success": False,
                        "error": f"Unsupported type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # ── Generate random filename & save input image permanently ──
    stored_filename = _random_filename(file.filename)
    stored_path     = os.path.join(UPLOAD_FOLDER, stored_filename)
    file.save(stored_path)

    source = request.form.get("source", "android")
    db     = _get_db()
    db_id  = None

    # ── DB: create request row immediately ───────────────────────
    if db:
        _, db_id = db.create_request(
            stored_filename=stored_filename,
            stored_path=stored_path,
            original_filename=file.filename or None,
            source=source,
        )
        db.update_request_status(db_id, "processing")

    t_start = time.time()

    try:
        b64, media_type, pil_img = get_processed_image(stored_path)

        engine_override = request.form.get("engine")
        if engine_override:
            from config import ENGINE_PRIORITY
            ENGINE_PRIORITY.clear()
            ENGINE_PRIORITY.insert(0, engine_override)

        raw, engine_used = extract_with_fallback(b64, media_type, pil_img)
        result = parse_response(raw, source_image=file.filename, engine=engine_used)
        data   = result.model_dump()

        processing_ms = (time.time() - t_start) * 1000

        logger.info(f"Extracted: {data.get('full_id') or data.get('raw_text', 'N/A')} "
                    f"via {engine_used} in {processing_ms:.0f}ms")

        # ── DB: log success ──────────────────────────────────────
        if db and db_id:
            db.log_engine_attempt(
                db_id=db_id,
                engine_name=engine_used,
                status="success",
                duration_ms=processing_ms,
            )
            db.save_result(
                db_id=db_id,
                data=data,
                engine_used=engine_used,
                processing_time_ms=processing_ms,
            )
            db.update_request_status(db_id, "success")

        return jsonify({
            "success":     True,
            "engine_used": engine_used,
            "data":        _build_response_data(data),
        }), 200

    except RuntimeError as e:
        processing_ms = (time.time() - t_start) * 1000
        error_msg = str(e)
        logger.error(f"All engines failed: {error_msg}")

        # ── DB: log failure ──────────────────────────────────────
        if db and db_id:
            db.update_request_status(db_id, "failed", error_message=error_msg)

        return jsonify({"success": False, "error": error_msg}), 503

    except Exception as e:
        processing_ms = (time.time() - t_start) * 1000
        error_msg = str(e)
        logger.error(f"Unexpected error: {error_msg}")

        if db and db_id:
            db.update_request_status(db_id, "failed", error_message=error_msg)

        return jsonify({"success": False, "error": "Processing failed",
                        "details": error_msg}), 500


# ─── Base64 Extract ──────────────────────────────────────────────
@ocr_bp.route("/extract/base64", methods=["POST"])
def extract_base64():
    body = request.get_json()
    if not body or "image" not in body:
        return jsonify({"success": False, "error": "JSON body with 'image' (base64) required"}), 400

    b64        = body["image"]
    media_type = body.get("media_type", "image/jpeg")
    source     = body.get("source", "api")
    db         = _get_db()
    db_id      = None

    # Save a copy of the raw b64 image for the record
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    stored_filename = _random_filename("upload.jpg")
    stored_path     = os.path.join(UPLOAD_FOLDER, stored_filename)

    try:
        import base64 as b64lib, io
        from PIL import Image
        img_bytes = b64lib.b64decode(b64)
        Image.open(io.BytesIO(img_bytes)).save(stored_path)
    except Exception:
        stored_path = "base64_input_not_saved"

    if db:
        _, db_id = db.create_request(
            stored_filename=stored_filename,
            stored_path=stored_path,
            original_filename=None,
            source=source,
        )
        db.update_request_status(db_id, "processing")

    t_start = time.time()

    try:
        import base64 as b64lib, io
        from PIL import Image
        from extractor.image_enhancer import enhance

        img = Image.open(io.BytesIO(b64lib.b64decode(b64))).convert("RGB")
        img = enhance(img)
        img.thumbnail((1024, 1024), Image.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        buf.seek(0)
        processed_b64 = b64lib.b64encode(buf.read()).decode("utf-8")

        engine_override = body.get("engine")
        if engine_override:
            from config import ENGINE_PRIORITY
            ENGINE_PRIORITY.clear()
            ENGINE_PRIORITY.insert(0, engine_override)

        raw, engine_used = extract_with_fallback(processed_b64, media_type, None)
        result = parse_response(raw, source_image="base64_input", engine=engine_used)
        data   = result.model_dump()

        processing_ms = (time.time() - t_start) * 1000

        if db and db_id:
            db.log_engine_attempt(db_id=db_id, engine_name=engine_used,
                                   status="success", duration_ms=processing_ms)
            db.save_result(db_id=db_id, data=data, engine_used=engine_used,
                            processing_time_ms=processing_ms)
            db.update_request_status(db_id, "success")

        return jsonify({
            "success":     True,
            "engine_used": engine_used,
            "data":        _build_response_data(data),
        }), 200

    except Exception as e:
        processing_ms = (time.time() - t_start) * 1000
        error_msg = str(e)
        if db and db_id:
            db.update_request_status(db_id, "failed", error_message=error_msg)
        return jsonify({"success": False, "error": error_msg}), 500


# ─── Batch Extract ───────────────────────────────────────────────
@ocr_bp.route("/extract/batch", methods=["POST"])
def extract_batch():
    if "images" not in request.files:
        return jsonify({"success": False, "error": "No images. Use key 'images'"}), 400

    files  = request.files.getlist("images")
    source = request.form.get("source", "android")
    db     = _get_db()

    if not files:
        return jsonify({"success": False, "error": "No files selected"}), 400

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    results  = []
    failures = []

    for file in files:
        if not allowed_file(file.filename):
            failures.append({"file": file.filename, "error": "File type not allowed"})
            continue

        stored_filename = _random_filename(file.filename)
        stored_path     = os.path.join(UPLOAD_FOLDER, stored_filename)
        file.save(stored_path)

        db_id = None
        if db:
            _, db_id = db.create_request(
                stored_filename=stored_filename,
                stored_path=stored_path,
                original_filename=file.filename or None,
                source=source,
            )
            db.update_request_status(db_id, "processing")

        t_start = time.time()

        try:
            b64, media_type, pil_img = get_processed_image(stored_path)

            engine_override = request.form.get("engine")
            if engine_override:
                from config import ENGINE_PRIORITY
                ENGINE_PRIORITY.clear()
                ENGINE_PRIORITY.insert(0, engine_override)

            raw, engine_used = extract_with_fallback(b64, media_type, pil_img)
            result = parse_response(raw, source_image=file.filename, engine=engine_used)
            data   = result.model_dump()

            processing_ms = (time.time() - t_start) * 1000

            if db and db_id:
                db.log_engine_attempt(db_id=db_id, engine_name=engine_used,
                                       status="success", duration_ms=processing_ms)
                db.save_result(db_id=db_id, data=data, engine_used=engine_used,
                                processing_time_ms=processing_ms)
                db.update_request_status(db_id, "success")

            results.append(_build_response_data(data))

        except Exception as e:
            processing_ms = (time.time() - t_start) * 1000
            error_msg = str(e)
            if db and db_id:
                db.update_request_status(db_id, "failed", error_message=error_msg)
            failures.append({"file": file.filename, "error": error_msg})

    return jsonify({
        "success":   True,
        "total":     len(files),
        "processed": len(results),
        "failed":    len(failures),
        "results":   results,
        "failures":  failures,
    }), 200
