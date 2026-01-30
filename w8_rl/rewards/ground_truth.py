"""
Ground Truth Metrics for Design2Code Evaluation.

Computes similarity between generated HTML rendering and reference screenshot.
These metrics serve as ground truth for validating CDP-based rewards.

Metrics:
- SSIM (Structural Similarity Index)
- CLIP similarity (semantic visual comparison)
- Block match (layout structure)
- Text match (text content comparison)
- Color match (color distribution)
"""

import base64
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

logger = logging.getLogger(__name__)

# Module-level cache for CLIP model to avoid reloading on every call
# Key: (model_name, pretrained), Value: (model, preprocess)
_CLIP_MODEL_CACHE: Dict[Tuple[str, str], Tuple] = {}


class GroundTruthError(Exception):
    """Raised when ground truth computation fails."""
    pass


@dataclass
class GroundTruthMetrics:
    """
    Ground truth metrics for Design2Code evaluation.

    All scores are normalized to [0, 1] where 1 = perfect match.
    None indicates the metric was unavailable (missing dependencies).
    """
    ssim: float  # Structural similarity (always computed)
    clip: Optional[float]  # CLIP semantic similarity (None if open_clip unavailable)
    block_match: float  # Layout structure similarity (always computed)
    text_match: Optional[float]  # Text content similarity (None if pytesseract unavailable)
    color_match: float  # Color distribution similarity (always computed)
    combined: float  # Weighted combination of available metrics

    def to_dict(self) -> Dict[str, Optional[float]]:
        """Convert to dictionary for JSON serialization."""
        return {
            "ssim": self.ssim,
            "clip": self.clip,  # May be None
            "block_match": self.block_match,
            "text_match": self.text_match,  # May be None
            "color_match": self.color_match,
            "combined": self.combined,
        }

    def is_complete(self) -> bool:
        """Check if all metrics were successfully computed."""
        return self.clip is not None and self.text_match is not None


# Default weights for combined score (from Design2Code paper)
DEFAULT_WEIGHTS = {
    "ssim": 0.2,
    "clip": 0.3,
    "block_match": 0.2,
    "text_match": 0.2,
    "color_match": 0.1,
}


def load_image(source: Union[str, Path, bytes]) -> Image.Image:
    """
    Load image from various sources.

    Args:
        source: File path, base64 string, or raw bytes

    Returns:
        PIL Image in RGB mode
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.exists():
            return Image.open(path).convert("RGB")
        # Assume base64 string
        try:
            img_bytes = base64.b64decode(source)
            return Image.open(BytesIO(img_bytes)).convert("RGB")
        except Exception:
            raise GroundTruthError(f"Cannot load image from: {source}")
    elif isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    else:
        raise GroundTruthError(f"Unsupported image source type: {type(source)}")


def resize_to_match(
    img: Image.Image,
    target_size: Tuple[int, int],
) -> Image.Image:
    """Resize image to match target size if needed."""
    if img.size != target_size:
        logger.debug(f"Resizing {img.size} -> {target_size}")
        return img.resize(target_size, Image.LANCZOS)
    return img


def compute_ssim(
    reference: Union[str, Path, bytes, Image.Image],
    generated: Union[str, Path, bytes, Image.Image],
    target_width: int = 1280,
    viewport_height: int = 720,
) -> float:
    """
    Compute SSIM between reference and generated images.

    Handles variable-height reference images properly:
    1. Resize both to target_width (preserving aspect ratio for reference)
    2. Crop both to viewport_height from top (compare visible portion)

    This avoids distorting tall reference images by squishing them.

    Args:
        reference: Reference image (ground truth)
        generated: Generated image (from rendered HTML)
        target_width: Target width in pixels (default 1280)
        viewport_height: Viewport height to compare (default 720)

    Returns:
        SSIM score from 0.0 to 1.0
    """
    try:
        # Load images
        if isinstance(reference, Image.Image):
            ref_img = reference.convert("RGB")
        else:
            ref_img = load_image(reference)

        if isinstance(generated, Image.Image):
            gen_img = generated.convert("RGB")
        else:
            gen_img = load_image(generated)

        # Get original dimensions
        ref_w, ref_h = ref_img.size
        gen_w, gen_h = gen_img.size

        logger.debug(f"Reference: {ref_w}x{ref_h}, Generated: {gen_w}x{gen_h}")

        # Resize reference to target width (preserve aspect ratio)
        if ref_w != target_width:
            scale = target_width / ref_w
            new_ref_h = int(ref_h * scale)
            ref_img = ref_img.resize((target_width, new_ref_h), Image.LANCZOS)
            logger.debug(f"Resized reference to {target_width}x{new_ref_h}")

        # Resize generated to target width (preserve aspect ratio)
        if gen_w != target_width:
            scale = target_width / gen_w
            new_gen_h = int(gen_h * scale)
            gen_img = gen_img.resize((target_width, new_gen_h), Image.LANCZOS)
            logger.debug(f"Resized generated to {target_width}x{new_gen_h}")

        # Get heights after resize
        _, ref_h = ref_img.size
        _, gen_h = gen_img.size

        # Determine comparison height (minimum of reference, generated, and viewport)
        compare_height = min(ref_h, gen_h, viewport_height)

        # Crop both to comparison height from top
        ref_img = ref_img.crop((0, 0, target_width, compare_height))
        gen_img = gen_img.crop((0, 0, target_width, compare_height))

        logger.debug(f"Comparing at {target_width}x{compare_height}")

        # Convert to numpy
        ref_arr = np.array(ref_img)
        gen_arr = np.array(gen_img)

        # Compute SSIM
        score = ssim(ref_arr, gen_arr, channel_axis=2, data_range=255)

        final_score = max(0.0, float(score))
        logger.info(f"[Ground Truth] SSIM at {target_width}x{compare_height}: {final_score:.4f}")
        return final_score

    except Exception as e:
        logger.error(f"SSIM computation failed: {e}")
        return 0.0


def compute_clip_similarity(
    reference: Union[str, Path, bytes, Image.Image],
    generated: Union[str, Path, bytes, Image.Image],
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
) -> Optional[float]:
    """
    Compute CLIP similarity between reference and generated images.

    Uses CLIP embeddings to measure semantic visual similarity.
    Returns None if open_clip is not available or computation fails.
    Uses open_clip for lighter weight implementation.

    Args:
        reference: Reference image
        generated: Generated image
        model_name: CLIP model architecture (e.g., "ViT-B-32", "ViT-L-14")
        pretrained: Pretrained weights to use (e.g., "openai", "laion2b_s34b_b79k")

    Returns:
        Cosine similarity from 0.0 to 1.0
    """
    try:
        # Import open_clip lazily
        import open_clip
        import torch

        # Load images
        if isinstance(reference, Image.Image):
            ref_img = reference.convert("RGB")
        else:
            ref_img = load_image(reference)

        if isinstance(generated, Image.Image):
            gen_img = generated.convert("RGB")
        else:
            gen_img = load_image(generated)

        # Load model from cache or create new (PERFORMANCE FIX: avoid reloading)
        cache_key = (model_name, pretrained)
        if cache_key in _CLIP_MODEL_CACHE:
            model, preprocess = _CLIP_MODEL_CACHE[cache_key]
            logger.debug(f"Using cached CLIP model: {model_name} ({pretrained})")
        else:
            logger.info(f"Loading CLIP model: {model_name} ({pretrained}) - will be cached")
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
            )
            model.eval()
            _CLIP_MODEL_CACHE[cache_key] = (model, preprocess)
            logger.info(f"CLIP model cached: {model_name} ({pretrained})")

        # Preprocess images
        ref_tensor = preprocess(ref_img).unsqueeze(0)
        gen_tensor = preprocess(gen_img).unsqueeze(0)

        # Get embeddings
        with torch.no_grad():
            ref_features = model.encode_image(ref_tensor)
            gen_features = model.encode_image(gen_tensor)

        # Normalize embeddings
        ref_features = ref_features / ref_features.norm(dim=-1, keepdim=True)
        gen_features = gen_features / gen_features.norm(dim=-1, keepdim=True)

        # Cosine similarity
        similarity = torch.nn.functional.cosine_similarity(
            ref_features,
            gen_features,
        ).item()

        # Convert from [-1, 1] to [0, 1]
        score = (similarity + 1.0) / 2.0
        logger.info(f"[Ground Truth] CLIP similarity: {score:.4f} (raw={similarity:.4f})")
        return score

    except ImportError as e:
        logger.warning(f"open_clip not available ({e}), CLIP similarity disabled")
        return None  # Return None when unavailable - NEVER use placeholder values
    except Exception as e:
        logger.error(f"CLIP similarity failed: {e}")
        return None  # Return None on error - caller must handle missing value


def compute_block_match(
    reference: Union[str, Path, bytes, Image.Image],
    generated: Union[str, Path, bytes, Image.Image],
    block_size: int = 32,
) -> float:
    """
    Compute block-level layout similarity.

    Divides images into blocks and compares their structure.

    Args:
        reference: Reference image
        generated: Generated image
        block_size: Size of blocks to compare

    Returns:
        Block match score from 0.0 to 1.0
    """
    try:
        # Load images
        if isinstance(reference, Image.Image):
            ref_img = reference.convert("RGB")
        else:
            ref_img = load_image(reference)

        if isinstance(generated, Image.Image):
            gen_img = generated.convert("RGB")
        else:
            gen_img = load_image(generated)

        # Resize generated to match reference
        gen_img = resize_to_match(gen_img, ref_img.size)

        # Convert to numpy
        ref_arr = np.array(ref_img)
        gen_arr = np.array(gen_img)

        h, w = ref_arr.shape[:2]
        n_blocks_h = h // block_size
        n_blocks_w = w // block_size

        if n_blocks_h == 0 or n_blocks_w == 0:
            # Image too small for blocking, fall back to pixel comparison
            return 1.0 - np.mean(np.abs(ref_arr - gen_arr)) / 255.0

        # Compare block-level statistics
        matches = 0
        total = 0

        for i in range(n_blocks_h):
            for j in range(n_blocks_w):
                y1, y2 = i * block_size, (i + 1) * block_size
                x1, x2 = j * block_size, (j + 1) * block_size

                ref_block = ref_arr[y1:y2, x1:x2]
                gen_block = gen_arr[y1:y2, x1:x2]

                # Compare mean color and variance
                ref_mean = np.mean(ref_block)
                gen_mean = np.mean(gen_block)
                ref_std = np.std(ref_block)
                gen_std = np.std(gen_block)

                # Block matches if mean and variance are similar
                mean_diff = abs(ref_mean - gen_mean) / 255.0
                std_diff = abs(ref_std - gen_std) / 128.0  # Normalize std

                if mean_diff < 0.15 and std_diff < 0.3:
                    matches += 1
                total += 1

        return matches / total if total > 0 else 0.0

    except Exception as e:
        logger.error(f"Block match failed: {e}")
        return 0.0


def compute_text_match(
    reference: Union[str, Path, bytes, Image.Image],
    generated: Union[str, Path, bytes, Image.Image],
) -> Optional[float]:
    """
    Compute text content similarity using OCR.

    Uses pytesseract to extract text and compare.
    Returns None if pytesseract is not available or computation fails.

    Args:
        reference: Reference image
        generated: Generated image

    Returns:
        Text similarity score from 0.0 to 1.0, or None if unavailable
    """
    try:
        import pytesseract
        from difflib import SequenceMatcher

        # Load images
        if isinstance(reference, Image.Image):
            ref_img = reference.convert("RGB")
        else:
            ref_img = load_image(reference)

        if isinstance(generated, Image.Image):
            gen_img = generated.convert("RGB")
        else:
            gen_img = load_image(generated)

        # Resize generated to match reference
        gen_img = resize_to_match(gen_img, ref_img.size)

        # Extract text
        ref_text = pytesseract.image_to_string(ref_img)
        gen_text = pytesseract.image_to_string(gen_img)

        # Clean text
        ref_text = " ".join(ref_text.split())
        gen_text = " ".join(gen_text.split())

        if not ref_text and not gen_text:
            return 1.0  # Both empty = match
        if not ref_text or not gen_text:
            return 0.0  # One empty = no match

        # Sequence similarity
        return SequenceMatcher(None, ref_text, gen_text).ratio()

    except ImportError:
        logger.warning("pytesseract not available, text match disabled")
        return None  # Return None when unavailable - NEVER use placeholder values
    except Exception as e:
        logger.error(f"Text match failed: {e}")
        return None  # Return None on error - caller must handle missing value


def compute_color_match(
    reference: Union[str, Path, bytes, Image.Image],
    generated: Union[str, Path, bytes, Image.Image],
    n_bins: int = 64,
) -> float:
    """
    Compute color distribution similarity.

    Compares color histograms between images.

    Args:
        reference: Reference image
        generated: Generated image
        n_bins: Number of bins for histogram

    Returns:
        Color match score from 0.0 to 1.0
    """
    try:
        # Load images
        if isinstance(reference, Image.Image):
            ref_img = reference.convert("RGB")
        else:
            ref_img = load_image(reference)

        if isinstance(generated, Image.Image):
            gen_img = generated.convert("RGB")
        else:
            gen_img = load_image(generated)

        # Resize generated to match reference
        gen_img = resize_to_match(gen_img, ref_img.size)

        # Convert to numpy
        ref_arr = np.array(ref_img)
        gen_arr = np.array(gen_img)

        # Compute histograms for each channel
        similarities = []
        for c in range(3):  # RGB
            ref_hist, _ = np.histogram(ref_arr[:, :, c], bins=n_bins, range=(0, 256))
            gen_hist, _ = np.histogram(gen_arr[:, :, c], bins=n_bins, range=(0, 256))

            # Normalize
            ref_hist = ref_hist.astype(np.float64) / ref_hist.sum()
            gen_hist = gen_hist.astype(np.float64) / gen_hist.sum()

            # Histogram intersection (similarity)
            similarity = np.minimum(ref_hist, gen_hist).sum()
            similarities.append(similarity)

        return np.mean(similarities)

    except Exception as e:
        logger.error(f"Color match failed: {e}")
        return 0.0


def compute_ground_truth_metrics(
    reference: Union[str, Path, bytes, Image.Image],
    generated: Union[str, Path, bytes, Image.Image],
    weights: Optional[Dict[str, float]] = None,
    include_clip: bool = True,
    include_text: bool = True,
) -> GroundTruthMetrics:
    """
    Compute all ground truth metrics for Design2Code evaluation.

    Args:
        reference: Reference image (ground truth screenshot)
        generated: Generated image (rendered HTML screenshot)
        weights: Custom weights for combined score (defaults to DEFAULT_WEIGHTS)
        include_clip: Whether to include CLIP similarity (slow, requires transformers)
        include_text: Whether to include text match (requires pytesseract)

    Returns:
        GroundTruthMetrics with all scores
    """
    weights = weights or DEFAULT_WEIGHTS

    logger.info("[Ground Truth] Computing metrics...")

    # SSIM (always computed)
    ssim_score = compute_ssim(reference, generated)
    logger.info(f"[Ground Truth] SSIM: {ssim_score:.4f}")

    # CLIP (optional, slow)
    if include_clip:
        clip_score = compute_clip_similarity(reference, generated)
        if clip_score is None:
            logger.warning("[Ground Truth] CLIP: UNAVAILABLE (dependencies missing)")
        else:
            logger.info(f"[Ground Truth] CLIP: {clip_score:.4f}")
    else:
        clip_score = None  # Not requested - NEVER use placeholder values
        logger.info("[Ground Truth] CLIP: SKIPPED (not requested)")

    # Block match
    block_score = compute_block_match(reference, generated)
    logger.info(f"[Ground Truth] Block: {block_score:.4f}")

    # Text match (optional)
    if include_text:
        text_score = compute_text_match(reference, generated)
        if text_score is None:
            logger.warning("[Ground Truth] Text: UNAVAILABLE (dependencies missing)")
        else:
            logger.info(f"[Ground Truth] Text: {text_score:.4f}")
    else:
        text_score = None  # Not requested - NEVER use placeholder values
        logger.info("[Ground Truth] Text: SKIPPED (not requested)")

    # Color match
    color_score = compute_color_match(reference, generated)
    logger.info(f"[Ground Truth] Color: {color_score:.4f}")

    # Combined score - only include metrics that are available
    # Use dynamic weights based on what's actually computed
    available_weights = {}
    available_scores = {}

    # Always available
    available_weights["ssim"] = weights.get("ssim", 0.2)
    available_scores["ssim"] = ssim_score
    available_weights["block_match"] = weights.get("block_match", 0.2)
    available_scores["block_match"] = block_score
    available_weights["color_match"] = weights.get("color_match", 0.1)
    available_scores["color_match"] = color_score

    # Optional metrics
    if clip_score is not None:
        available_weights["clip"] = weights.get("clip", 0.3)
        available_scores["clip"] = clip_score
    if text_score is not None:
        available_weights["text_match"] = weights.get("text_match", 0.2)
        available_scores["text_match"] = text_score

    # Normalize weights to sum to 1.0
    total_weight = sum(available_weights.values())
    if total_weight > 0:
        combined = sum(
            (w / total_weight) * available_scores[k]
            for k, w in available_weights.items()
        )
    else:
        combined = 0.0

    logger.info(f"[Ground Truth] Combined: {combined:.4f} (using {len(available_scores)} metrics)")

    return GroundTruthMetrics(
        ssim=ssim_score,
        clip=clip_score,
        block_match=block_score,
        text_match=text_score,
        color_match=color_score,
        combined=combined,
    )


def compute_ground_truth_from_paths(
    reference_path: Union[str, Path],
    generated_path: Union[str, Path],
    **kwargs,
) -> GroundTruthMetrics:
    """
    Compute ground truth metrics from file paths.

    Convenience function for CLI usage.

    Args:
        reference_path: Path to reference image
        generated_path: Path to generated image
        **kwargs: Additional arguments passed to compute_ground_truth_metrics

    Returns:
        GroundTruthMetrics
    """
    reference_path = Path(reference_path)
    generated_path = Path(generated_path)

    if not reference_path.exists():
        raise GroundTruthError(f"Reference image not found: {reference_path}")
    if not generated_path.exists():
        raise GroundTruthError(f"Generated image not found: {generated_path}")

    return compute_ground_truth_metrics(reference_path, generated_path, **kwargs)
