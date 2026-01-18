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


class VisualRewardError(Exception):
    """Raised when visual reward computation fails."""
    pass


def compute_screenshot_similarity(
    gold_b64: str,
    current_b64: str,
    strict: bool = True,
) -> float:
    """
    Compute visual similarity between screenshots using SSIM.

    Args:
        gold_b64: Base64-encoded gold (reference) screenshot
        current_b64: Base64-encoded current screenshot to compare
        strict: If True, raise exception on error instead of returning 0.0

    Returns:
        Similarity score from 0.0 to 1.0 (1.0 = identical)

    Raises:
        VisualRewardError: If computation fails and strict=True
    """
    # Validate inputs
    if not gold_b64:
        msg = "Gold screenshot is empty/None - cannot compute visual reward"
        logger.error(f"[Visual Reward] ERROR: {msg}")
        if strict:
            raise VisualRewardError(msg)
        return 0.0

    if not current_b64:
        msg = "Current screenshot is empty/None - cannot compute visual reward"
        logger.error(f"[Visual Reward] ERROR: {msg}")
        if strict:
            raise VisualRewardError(msg)
        return 0.0

    try:
        # Decode images
        logger.debug(f"[Visual Reward] Decoding gold screenshot ({len(gold_b64)} chars)")
        gold_img = Image.open(BytesIO(base64.b64decode(gold_b64)))
        logger.debug(f"[Visual Reward] Gold image size: {gold_img.size}, mode: {gold_img.mode}")

        logger.debug(f"[Visual Reward] Decoding current screenshot ({len(current_b64)} chars)")
        current_img = Image.open(BytesIO(base64.b64decode(current_b64)))
        logger.debug(f"[Visual Reward] Current image size: {current_img.size}, mode: {current_img.mode}")

        # Resize to match if needed (using gold as reference)
        if gold_img.size != current_img.size:
            logger.info(f"[Visual Reward] Resizing current {current_img.size} -> gold {gold_img.size}")
            current_img = current_img.resize(gold_img.size, Image.LANCZOS)

        # Convert to numpy arrays
        gold_arr = np.array(gold_img.convert("RGB"))
        current_arr = np.array(current_img.convert("RGB"))

        logger.debug(f"[Visual Reward] Array shapes: gold={gold_arr.shape}, current={current_arr.shape}")

        # SSIM (perceptual similarity)
        # channel_axis=2 for RGB images
        score = ssim(gold_arr, current_arr, channel_axis=2, data_range=255)

        # Ensure we don't return negative (SSIM can technically be -1 to 1)
        final_score = max(0.0, float(score))

        logger.info(f"[Visual Reward] SSIM score: {final_score:.4f} (raw={score:.4f})")

        return final_score

    except Exception as e:
        msg = f"Error computing visual reward: {e}"
        logger.error(f"[Visual Reward] ERROR: {msg}")
        if strict:
            raise VisualRewardError(msg) from e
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
