"""
image_enhancer.py — Multi-layer enhancement pipeline for gas cylinder OCR.

Performance strategy:
  - Adaptive denoise: measure noise score first (2ms), only run the heavy
    fastNlMeans (~1-2s) when the image actually needs it. Clean images skip it.
  - All other layers are fast (<50ms each).
  - Total cost: ~100-200ms for clean images, ~1.5-2.5s for noisy ones.
  - Caller (file_handler) runs this in a ThreadPoolExecutor so Flask is non-blocking.

Layers (in order):
  1. Upscale small images        — text pixels large enough for model
  2. Gamma correction            — lifts dark/storage-facility shots (adaptive)
  3. CLAHE                       — adaptive contrast, recovers faded stamps
  4. Adaptive denoise            — metallic grain/brush marks (skipped if clean)
  5. Glare suppression           — blown-out specular highlights on curved metal
  6. Unsharp mask                — crisp edges, separates 0/D, 8/B, 1/I
"""

import cv2
import numpy as np
from PIL import Image
from utils.logger import logger


# ── Tuneable constants ────────────────────────────────────────────

MIN_DIMENSION       = 800    # upscale if smallest side < this

CLAHE_CLIP_LIMIT    = 2.5
CLAHE_TILE_GRID     = 8

# Adaptive denoise thresholds
NOISE_SCORE_THRESHOLD = 8.0  # Laplacian variance below this = noisy image
DENOISE_H             = 7
DENOISE_H_COLOR       = 7
DENOISE_TEMPLATE      = 7
DENOISE_SEARCH        = 21

GLARE_PERCENTILE    = 97
GLARE_BLEND         = 0.55

SHARPEN_SIGMA       = 1.2
SHARPEN_AMOUNT      = 1.6
SHARPEN_THRESHOLD   = 3

DARK_THRESHOLD      = 90
GAMMA_CORRECTION    = 0.65


# ── Noise detection (fast — ~2ms) ─────────────────────────────────

def _noise_score(img: np.ndarray) -> float:
    """
    Estimate image noise using Laplacian variance.
    Low variance = blurry/noisy. High variance = sharp/clean.
    Threshold NOISE_SCORE_THRESHOLD separates noisy from clean.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap  = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


# ── Layers ────────────────────────────────────────────────────────

def _upscale_if_small(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if min(h, w) < MIN_DIMENSION:
        scale = MIN_DIMENSION / min(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_CUBIC)
        logger.info(f"[Enhancer] Upscaled {w}×{h} → {img.shape[1]}×{img.shape[0]}")
    return img


def _gamma_correct(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < DARK_THRESHOLD:
        inv_gamma = 1.0 / GAMMA_CORRECTION
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                          for i in range(256)], dtype=np.uint8)
        logger.info(f"[Enhancer] Dark image — gamma={GAMMA_CORRECTION}")
        return cv2.LUT(img, table)
    return img


def _apply_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT,
                             tileGridSize=(CLAHE_TILE_GRID, CLAHE_TILE_GRID))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


def _adaptive_denoise(img: np.ndarray) -> np.ndarray:
    """
    Only run heavy denoising if noise score says the image needs it.
    Saves 1-2 seconds for clean/good-quality images.
    """
    score = _noise_score(img)
    if score < NOISE_SCORE_THRESHOLD:
        logger.info(f"[Enhancer] Noisy image (score={score:.1f}) — denoising")
        return cv2.fastNlMeansDenoisingColored(
            img, None,
            DENOISE_H, DENOISE_H_COLOR,
            DENOISE_TEMPLATE, DENOISE_SEARCH
        )
    logger.info(f"[Enhancer] Clean image (score={score:.1f}) — skipping denoise")
    return img


def _suppress_glare(img: np.ndarray) -> np.ndarray:
    gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    threshold = np.percentile(gray, GLARE_PERCENTILE)
    mask      = cv2.GaussianBlur((gray > threshold).astype(np.float32), (21, 21), 0)
    blurred   = cv2.GaussianBlur(img.astype(np.float32), (31, 31), 0)
    mask3     = np.stack([mask] * 3, axis=-1)
    suppressed = img.astype(np.float32) * (1 - mask3 * GLARE_BLEND) + blurred * (mask3 * GLARE_BLEND)
    return np.clip(suppressed, 0, 255).astype(np.uint8)


def _unsharp_mask(img: np.ndarray) -> np.ndarray:
    blurred   = cv2.GaussianBlur(img, (0, 0), SHARPEN_SIGMA)
    diff      = cv2.subtract(img.astype(np.float32), blurred.astype(np.float32))
    mask      = np.abs(diff) > SHARPEN_THRESHOLD
    sharpened = img.astype(np.float32) + SHARPEN_AMOUNT * diff * mask
    return np.clip(sharpened, 0, 255).astype(np.uint8)


# ── Public API ────────────────────────────────────────────────────

def enhance(pil_image: Image.Image) -> Image.Image:
    """
    Run enhancement pipeline on a PIL Image.
    Returns enhanced PIL Image.

    Fast path  (~100-200ms): clean image  → skips denoise
    Slow path  (~1.5-2.5s):  noisy image  → full pipeline
    """
    img = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    original = img.shape[:2]

    img = _upscale_if_small(img)
    img = _gamma_correct(img)
    img = _apply_clahe(img)
    img = _adaptive_denoise(img)       # ← skipped automatically if image is clean
    img = _suppress_glare(img)
    img = _unsharp_mask(img)

    logger.info(f"[Enhancer] Done. {original} → {img.shape[:2]}")
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
