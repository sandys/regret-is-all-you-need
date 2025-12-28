"""
Visual reward computation using SSIM (Structural Similarity Index).

Compares screenshots to compute perceptual similarity for visual bug fixing.
"""

import base64
import logging
import numpy as np
from io import BytesIO
from PIL import Image
from skimage.metrics import structural_similarity as ssim

logger = logging.getLogger(__name__)


def compute_screenshot_similarity(gold_b64: str, current_b64: str) -> float:
    """
    Compute visual similarity between screenshots using SSIM.

    Args:
        gold_b64: Base64-encoded gold (reference) screenshot
        current_b64: Base64-encoded current screenshot to compare

    Returns:
        Similarity score from 0.0 to 1.0 (1.0 = identical)
    """
    if not gold_b64 or not current_b64:
        return 0.0

    try:
        # Decode images
        gold_img = Image.open(BytesIO(base64.b64decode(gold_b64)))
        current_img = Image.open(BytesIO(base64.b64decode(current_b64)))

        # Resize to match if needed (using gold as reference)
        if gold_img.size != current_img.size:
            current_img = current_img.resize(gold_img.size, Image.LANCZOS)

        # Convert to numpy arrays
        gold_arr = np.array(gold_img.convert("RGB"))
        current_arr = np.array(current_img.convert("RGB"))

        # SSIM (perceptual similarity)
        # channel_axis=2 for RGB images
        score = ssim(gold_arr, current_arr, channel_axis=2, data_range=255)

        # Ensure we don't return negative (SSIM can technically be -1 to 1)
        return max(0.0, float(score))

    except Exception as e:
        logger.error(f"Error computing visual reward: {e}")
        return 0.0


def compute_pixel_diff(gold_b64: str, current_b64: str) -> float:
    """
    Compute simple pixel-level difference between screenshots.

    Alternative to SSIM for faster computation.

    Args:
        gold_b64: Base64-encoded gold screenshot
        current_b64: Base64-encoded current screenshot

    Returns:
        Similarity score from 0.0 to 1.0 (1.0 = identical)
    """
    if not gold_b64 or not current_b64:
        return 0.0

    try:
        gold_img = Image.open(BytesIO(base64.b64decode(gold_b64)))
        current_img = Image.open(BytesIO(base64.b64decode(current_b64)))

        if gold_img.size != current_img.size:
            current_img = current_img.resize(gold_img.size, Image.LANCZOS)

        gold_arr = np.array(gold_img.convert("RGB")).astype(np.float32)
        current_arr = np.array(current_img.convert("RGB")).astype(np.float32)

        # Mean absolute difference normalized to [0, 1]
        diff = np.abs(gold_arr - current_arr).mean() / 255.0

        # Convert to similarity (1 - diff)
        return 1.0 - diff

    except Exception as e:
        logger.error(f"Error computing pixel diff: {e}")
        return 0.0
