import base64, json, csv, os
from pathlib import Path
from PIL import Image
import io
from config import OUTPUT_DIR

def load_image_as_base64(image_path: str) -> tuple:
    path = Path(image_path)
    ext  = path.suffix.lower()
    media_map = {".jpg":"image/jpeg",".jpeg":"image/jpeg",
                 ".png":"image/png",".webp":"image/webp"}
    media_type = media_map.get(ext, "image/jpeg")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8"), media_type

# Thread pool for non-blocking image enhancement.
# Workers = 4 handles up to 4 concurrent enhancement jobs without GIL contention
# (OpenCV releases the GIL for compute-heavy ops like fastNlMeans).
from concurrent.futures import ThreadPoolExecutor as _TPE
_enhance_pool = _TPE(max_workers=4, thread_name_prefix="img_enhance")


def _run_enhancement(image_path: str, max_size: tuple) -> tuple:
    """Blocking enhancement — runs inside thread pool worker."""
    from extractor.image_enhancer import enhance
    img = Image.open(image_path).convert("RGB")
    img = enhance(img)                         # full pipeline
    img.thumbnail(max_size, Image.LANCZOS)     # cap size after enhancement
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    buf.seek(0)
    pil_img = Image.open(buf)
    return b64, "image/jpeg", pil_img


def preprocess_and_encode(image_path: str, max_size=(1024, 1024)) -> tuple:
    """
    Load -> enhance (thread pool) -> base64.

    Enhancement is submitted to _enhance_pool so Flask worker thread is not
    blocked during the heavy OpenCV ops. The .result() call waits for
    completion before we proceed to the model API call — but other Flask
    requests can be served concurrently during that wait.

    Timing:
      Clean image  → ~100-200ms  (adaptive denoise skipped)
      Noisy image  → ~1.5-2.5s  (full pipeline)
      Model API    → ~3-5s
    """
    future = _enhance_pool.submit(_run_enhancement, image_path, max_size)
    return future.result()  # blocks this request only, not the server

def save_result_json(data: dict, filename: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = Path(OUTPUT_DIR) / f"{filename}.json"
    with open(out, "w") as f:
        json.dump(data, f, indent=2)
    return str(out)

def save_results_csv(results: list, filename: str = "all_results") -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = Path(OUTPUT_DIR) / f"{filename}.csv"
    if not results:
        return ""
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    return str(out)

# import base64, json, csv, os
# from pathlib import Path
# from PIL import Image
# import io
# from config import OUTPUT_DIR

# def load_image_as_base64(image_path: str) -> tuple:
#     path = Path(image_path)
#     ext  = path.suffix.lower()
#     media_map = {".jpg":"image/jpeg",".jpeg":"image/jpeg",
#                  ".png":"image/png",".webp":"image/webp"}
#     media_type = media_map.get(ext, "image/jpeg")
#     with open(path, "rb") as f:
#         return base64.b64encode(f.read()).decode("utf-8"), media_type

# def preprocess_and_encode(image_path: str, max_size=(1024,1024)) -> tuple:
#     """Resize + enhance + return base64 & PIL Image."""
#     from PIL import ImageEnhance
#     img = Image.open(image_path).convert("RGB")
#     img.thumbnail(max_size, Image.LANCZOS)
#     img = ImageEnhance.Contrast(img).enhance(1.6)
#     img = ImageEnhance.Sharpness(img).enhance(2.0)
#     buf = io.BytesIO()
#     img.save(buf, format="JPEG", quality=95)
#     buf.seek(0)
#     b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
#     buf.seek(0)
#     pil_img = Image.open(buf)
#     return b64, "image/jpeg", pil_img

# def save_result_json(data: dict, filename: str) -> str:
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#     out = Path(OUTPUT_DIR) / f"{filename}.json"
#     with open(out, "w") as f:
#         json.dump(data, f, indent=2)
#     return str(out)

# def save_results_csv(results: list, filename: str = "all_results") -> str:
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#     out = Path(OUTPUT_DIR) / f"{filename}.csv"
#     if not results:
#         return ""
#     with open(out, "w", newline="") as f:
#         writer = csv.DictWriter(f, fieldnames=results[0].keys())
#         writer.writeheader()
#         writer.writerows(results)
#     return str(out)