#!/usr/bin/env python3
"""
Design2Code Ground Truth Evaluation Wrapper.

Provides a clean interface to run the official Design2Code evaluation metrics.
Outputs JSON with all 5 metrics for comparison with CDP-based rewards.

Usage:
    python evaluate.py --reference ref.html --generated gen.html --output scores.json
    python evaluate.py --reference-image ref.png --generated gen.html --output scores.json
"""

import argparse
import json
import os
import sys
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

# Add Design2Code to path
sys.path.insert(0, "/app/design2code")


def take_screenshot(html_path: str, output_path: str, width: int = 1280, height: int = 720) -> bool:
    """
    Take a screenshot of an HTML file using Playwright.

    Args:
        html_path: Path to HTML file
        output_path: Path to save screenshot
        width: Viewport width
        height: Viewport height

    Returns:
        True if successful
    """
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": width, "height": height})
            page = context.new_page()

            # Load HTML file
            file_url = f"file://{os.path.abspath(html_path)}"
            page.goto(file_url, wait_until="networkidle")

            # Wait for rendering
            page.wait_for_timeout(1000)

            # Take screenshot
            page.screenshot(path=output_path, full_page=False)

            browser.close()
            return True

    except Exception as e:
        print(f"Screenshot failed: {e}", file=sys.stderr)
        return False


def run_design2code_eval(
    reference_html: str,
    generated_html: str,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Run the official Design2Code evaluation.

    Args:
        reference_html: Path to reference HTML file
        generated_html: Path to generated HTML file
        debug: Enable debug output

    Returns:
        Dictionary with all 5 metrics
    """
    try:
        from Design2Code.metrics.visual_score import visual_eval_v3_multi
    except ImportError:
        # Try alternative import
        try:
            from metrics.visual_score import visual_eval_v3_multi
        except ImportError as e:
            print(f"Failed to import Design2Code metrics: {e}", file=sys.stderr)
            return {"error": str(e)}

    try:
        # Design2Code expects: [[list of predictions], original]
        results = visual_eval_v3_multi([[generated_html], reference_html], debug=debug)

        if not results or len(results) == 0:
            return {"error": "No results returned from evaluation"}

        # Parse results: (total_area, final_score, (size, text, position, color, clip))
        result = results[0]

        if len(result) >= 3:
            total_area = result[0]
            final_score = result[1]
            components = result[2] if len(result) > 2 else (0, 0, 0, 0, 0)

            return {
                "final_score": float(final_score),
                "total_area": float(total_area),
                "block_match": float(components[0]) if len(components) > 0 else 0.0,
                "text": float(components[1]) if len(components) > 1 else 0.0,
                "position": float(components[2]) if len(components) > 2 else 0.0,
                "color": float(components[3]) if len(components) > 3 else 0.0,
                "clip": float(components[4]) if len(components) > 4 else 0.0,
            }
        else:
            return {"error": f"Unexpected result format: {result}"}

    except Exception as e:
        import traceback
        return {
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def compute_clip_similarity(
    reference_path: str,
    generated_path: str,
) -> float:
    """
    Compute CLIP similarity between two images.

    This is a standalone CLIP computation that doesn't require HTML.

    Args:
        reference_path: Path to reference image
        generated_path: Path to generated image

    Returns:
        CLIP similarity score (0-1)
    """
    try:
        import torch
        import open_clip
        from PIL import Image

        # Load model
        model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
        model.eval()

        # Load and preprocess images
        ref_img = preprocess(Image.open(reference_path).convert("RGB")).unsqueeze(0)
        gen_img = preprocess(Image.open(generated_path).convert("RGB")).unsqueeze(0)

        # Get embeddings
        with torch.no_grad():
            ref_features = model.encode_image(ref_img)
            gen_features = model.encode_image(gen_img)

            # Normalize
            ref_features /= ref_features.norm(dim=-1, keepdim=True)
            gen_features /= gen_features.norm(dim=-1, keepdim=True)

            # Cosine similarity
            similarity = (ref_features @ gen_features.T).item()

        return float(similarity)

    except Exception as e:
        print(f"CLIP similarity failed: {e}", file=sys.stderr)
        return 0.0


def compute_simple_metrics(
    reference_path: str,
    generated_path: str,
) -> Dict[str, float]:
    """
    Compute simple image-based metrics without HTML parsing.

    Fallback when full Design2Code eval fails.

    Args:
        reference_path: Path to reference image
        generated_path: Path to generated image

    Returns:
        Dictionary with computed metrics
    """
    import numpy as np
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim

    metrics = {}

    try:
        # Load images
        ref_img = Image.open(reference_path).convert("RGB")
        gen_img = Image.open(generated_path).convert("RGB")

        # Resize generated to match reference
        if ref_img.size != gen_img.size:
            gen_img = gen_img.resize(ref_img.size, Image.LANCZOS)

        ref_arr = np.array(ref_img)
        gen_arr = np.array(gen_img)

        # SSIM
        metrics["ssim"] = float(ssim(ref_arr, gen_arr, channel_axis=2, data_range=255))

        # CLIP
        metrics["clip"] = compute_clip_similarity(reference_path, generated_path)

        # Color histogram similarity
        def hist_similarity(img1, img2, bins=64):
            sims = []
            for c in range(3):
                h1, _ = np.histogram(img1[:, :, c], bins=bins, range=(0, 256))
                h2, _ = np.histogram(img2[:, :, c], bins=bins, range=(0, 256))
                h1 = h1.astype(float) / h1.sum()
                h2 = h2.astype(float) / h2.sum()
                sims.append(np.minimum(h1, h2).sum())
            return np.mean(sims)

        metrics["color_histogram"] = float(hist_similarity(ref_arr, gen_arr))

        # Pixel-level similarity
        diff = np.abs(ref_arr.astype(float) - gen_arr.astype(float)).mean() / 255.0
        metrics["pixel_similarity"] = float(1.0 - diff)

    except Exception as e:
        print(f"Simple metrics failed: {e}", file=sys.stderr)

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Design2Code Ground Truth Evaluation"
    )
    parser.add_argument(
        "--reference",
        type=str,
        help="Path to reference HTML file",
    )
    parser.add_argument(
        "--reference-image",
        type=str,
        help="Path to reference screenshot (alternative to --reference)",
    )
    parser.add_argument(
        "--generated",
        type=str,
        required=True,
        help="Path to generated HTML file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="-",
        help="Output JSON file (- for stdout)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output",
    )
    parser.add_argument(
        "--viewport-width",
        type=int,
        default=1280,
        help="Screenshot viewport width",
    )
    parser.add_argument(
        "--viewport-height",
        type=int,
        default=720,
        help="Screenshot viewport height",
    )
    parser.add_argument(
        "--simple-only",
        action="store_true",
        help="Only compute simple metrics (SSIM, CLIP, color)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.reference and not args.reference_image:
        print("Error: Must provide either --reference or --reference-image", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(args.generated):
        print(f"Error: Generated file not found: {args.generated}", file=sys.stderr)
        sys.exit(1)

    results = {
        "reference": args.reference or args.reference_image,
        "generated": args.generated,
    }

    # Create temp directory for screenshots
    with tempfile.TemporaryDirectory() as tmpdir:
        # Take screenshot of generated HTML
        gen_screenshot = os.path.join(tmpdir, "generated.png")
        if not take_screenshot(
            args.generated,
            gen_screenshot,
            args.viewport_width,
            args.viewport_height,
        ):
            results["error"] = "Failed to take screenshot of generated HTML"
            results["design2code"] = None
        else:
            results["generated_screenshot"] = gen_screenshot

            # Get reference screenshot
            if args.reference_image:
                ref_screenshot = args.reference_image
            else:
                ref_screenshot = os.path.join(tmpdir, "reference.png")
                if not take_screenshot(
                    args.reference,
                    ref_screenshot,
                    args.viewport_width,
                    args.viewport_height,
                ):
                    results["error"] = "Failed to take screenshot of reference HTML"

            if "error" not in results:
                # Run simple metrics (always works)
                results["simple_metrics"] = compute_simple_metrics(ref_screenshot, gen_screenshot)

                # Run full Design2Code eval if not simple-only
                if not args.simple_only and args.reference:
                    results["design2code"] = run_design2code_eval(
                        args.reference,
                        args.generated,
                        debug=args.debug,
                    )
                elif args.simple_only or args.reference_image:
                    results["design2code"] = None
                    results["note"] = "Full Design2Code eval requires reference HTML, not just image"

    # Output results
    output_json = json.dumps(results, indent=2)

    if args.output == "-":
        print(output_json)
    else:
        with open(args.output, "w") as f:
            f.write(output_json)
        print(f"Results written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
