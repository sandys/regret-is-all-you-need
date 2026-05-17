"""
Design2Code Ground Truth Evaluation Integration.

Runs the official Design2Code evaluation metrics via Docker container
and returns results for comparison with CDP-based rewards.

The Design2Code benchmark uses 5 metrics:
1. Block Match - Layout structure similarity via Hungarian matching
2. Text - Character-level text content similarity
3. Position - Element position similarity (Chebyshev distance)
4. Color - Color accuracy using CIEDE2000 perceptual difference
5. CLIP - Visual similarity using CLIP embeddings

Reference: https://github.com/NoviScl/Design2Code
"""

import json
import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import docker

logger = logging.getLogger(__name__)

# Docker image name for Design2Code evaluation
DESIGN2CODE_IMAGE = "design2code-eval:latest"


@dataclass
class Design2CodeMetrics:
    """
    Official Design2Code evaluation metrics.

    All scores normalized to [0, 1] where 1 = perfect match.
    """
    block_match: float  # Layout structure similarity
    text: float  # Text content similarity
    position: float  # Element position similarity
    color: float  # Color accuracy (CIEDE2000)
    clip: float  # CLIP visual similarity
    final_score: float  # Weighted combination (equal weights)

    # Simple metrics (always available)
    ssim: Optional[float] = None
    color_histogram: Optional[float] = None
    pixel_similarity: Optional[float] = None

    # Metadata
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "block_match": self.block_match,
            "text": self.text,
            "position": self.position,
            "color": self.color,
            "clip": self.clip,
            "final_score": self.final_score,
            "ssim": self.ssim,
            "color_histogram": self.color_histogram,
            "pixel_similarity": self.pixel_similarity,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Design2CodeMetrics":
        """Create from dictionary."""
        design2code = data.get("design2code", {}) or {}
        simple = data.get("simple_metrics", {}) or {}

        return cls(
            block_match=design2code.get("block_match", 0.0),
            text=design2code.get("text", 0.0),
            position=design2code.get("position", 0.0),
            color=design2code.get("color", 0.0),
            clip=design2code.get("clip", simple.get("clip", 0.0)),
            final_score=design2code.get("final_score", 0.0),
            ssim=simple.get("ssim"),
            color_histogram=simple.get("color_histogram"),
            pixel_similarity=simple.get("pixel_similarity"),
            error=data.get("error") or design2code.get("error"),
        )


def check_design2code_image() -> bool:
    """Check if Design2Code Docker image is available."""
    try:
        client = docker.from_env()
        client.images.get(DESIGN2CODE_IMAGE)
        return True
    except docker.errors.ImageNotFound:
        return False
    except Exception as e:
        logger.warning(f"Failed to check Design2Code image: {e}")
        return False


def build_design2code_image(
    dockerfile_dir: Optional[str] = None,
    force: bool = False,
) -> bool:
    """
    Build the Design2Code evaluation Docker image.

    Args:
        dockerfile_dir: Directory containing Dockerfile (auto-detected if None)
        force: Force rebuild even if image exists

    Returns:
        True if build successful
    """
    if not force and check_design2code_image():
        logger.info(f"Design2Code image {DESIGN2CODE_IMAGE} already exists")
        return True

    # Find Dockerfile
    if dockerfile_dir is None:
        # Look in standard locations
        candidates = [
            Path(__file__).parent.parent.parent / "docker" / "design2code-eval",
            Path("/home/ray/app/docker/design2code-eval"),
        ]
        for candidate in candidates:
            if (candidate / "Dockerfile").exists():
                dockerfile_dir = str(candidate)
                break

    if dockerfile_dir is None:
        logger.error("Cannot find Design2Code Dockerfile")
        return False

    logger.info(f"Building Design2Code image from {dockerfile_dir}")

    try:
        client = docker.from_env()
        image, logs = client.images.build(
            path=dockerfile_dir,
            tag=DESIGN2CODE_IMAGE,
            rm=True,
            forcerm=True,
        )
        logger.info(f"Built Design2Code image: {image.id}")
        return True
    except Exception as e:
        logger.error(f"Failed to build Design2Code image: {e}")
        return False


def run_design2code_eval(
    generated_html: str,
    reference_image_path: str,
    reference_html_path: Optional[str] = None,
    timeout: int = 300,
    docker_network: Optional[str] = None,
) -> Design2CodeMetrics:
    """
    Run Design2Code evaluation via Docker.

    NOTE: This spawns a sibling container via Docker socket. Files must be
    shared via a host-mounted volume (not a container-local tmpdir).

    Args:
        generated_html: HTML content (string) or path to HTML file
        reference_image_path: Path to reference screenshot
        reference_html_path: Path to reference HTML (optional, enables full eval)
        timeout: Timeout in seconds
        docker_network: Docker network to connect to

    Returns:
        Design2CodeMetrics with evaluation results
    """
    import shutil
    import uuid

    client = docker.from_env()

    # Ensure image exists
    if not check_design2code_image():
        logger.warning("Design2Code image not found, attempting to build...")
        if not build_design2code_image():
            return Design2CodeMetrics(
                block_match=0.0, text=0.0, position=0.0, color=0.0, clip=0.0,
                final_score=0.0, error="Design2Code image not available",
            )

    # Use a shared directory that's accessible from host (for sibling container access)
    # The /home/ray/app/output directory is mounted from host, so sibling containers can access it
    shared_base = Path("/home/ray/app/output/d2c_eval_tmp")
    shared_base.mkdir(parents=True, exist_ok=True)

    # Create unique subdirectory for this evaluation
    eval_id = str(uuid.uuid4())[:8]
    shared_dir = shared_base / eval_id
    shared_dir.mkdir(parents=True, exist_ok=True)

    # Host path for Docker mount
    # The HOST_PROJECT_DIR env var contains the absolute host path to the project
    # Inside griddly-ray-worker: /home/ray/app/output -> host: $HOST_PROJECT_DIR/output
    host_project_dir = os.environ.get("HOST_PROJECT_DIR", "")
    if host_project_dir:
        # Convert container path to host path
        host_shared_dir = str(shared_dir).replace("/home/ray/app/", f"{host_project_dir}/")
    else:
        # Fallback: try to use the container path (may not work for sibling containers)
        logger.warning("HOST_PROJECT_DIR not set, sibling container mounts may fail")
        host_shared_dir = str(shared_dir)

    try:
        # Write generated HTML to file
        gen_html_path = shared_dir / "generated.html"
        # Check if it's a file path (not HTML content)
        # HTML content starts with < or whitespace+<, file paths don't
        is_file_path = (
            len(generated_html) < 500 and
            not generated_html.strip().startswith("<") and
            Path(generated_html).exists()
        )
        if is_file_path:
            shutil.copy(generated_html, gen_html_path)
        else:
            # It's HTML content
            gen_html_path.write_text(generated_html)

        # Copy reference image
        ref_img_path = shared_dir / "reference.png"
        shutil.copy(reference_image_path, ref_img_path)

        # Optionally copy reference HTML
        if reference_html_path and Path(reference_html_path).exists():
            ref_html_path = shared_dir / "reference.html"
            shutil.copy(reference_html_path, ref_html_path)
        else:
            ref_html_path = None

        # Output path
        output_path = shared_dir / "scores.json"

        # Build command
        cmd = [
            "--generated", "/data/generated.html",
            "--output", "/data/scores.json",
        ]

        if ref_html_path:
            cmd.extend(["--reference", "/data/reference.html"])
        else:
            cmd.extend(["--reference-image", "/data/reference.png"])

        # Run container
        # Mount using host path since we're spawning a sibling container
        # The design2code-eval container needs to access files from host filesystem
        logger.info(f"Running Design2Code evaluation: {' '.join(cmd)}")
        logger.info(f"Shared dir (container): {shared_dir}")
        logger.info(f"Shared dir (host mount): {host_shared_dir}")

        container_config = {
            "image": DESIGN2CODE_IMAGE,
            "command": cmd,
            "volumes": {host_shared_dir: {"bind": "/data", "mode": "rw"}},
            "detach": True,
            "remove": False,  # Keep for logs
        }

        if docker_network:
            container_config["network"] = docker_network

        try:
            container = client.containers.run(**container_config)

            # Wait for completion
            result = container.wait(timeout=timeout)
            exit_code = result.get("StatusCode", -1)

            # Get logs
            logs = container.logs().decode("utf-8")

            # Remove container
            container.remove()

            if exit_code != 0:
                logger.error(f"Design2Code eval failed (exit {exit_code}): {logs}")
                return Design2CodeMetrics(
                    block_match=0.0, text=0.0, position=0.0, color=0.0, clip=0.0,
                    final_score=0.0, error=f"Container exited with code {exit_code}",
                )

            # Read results
            if output_path.exists():
                with open(output_path) as f:
                    data = json.load(f)
                return Design2CodeMetrics.from_dict(data)
            else:
                logger.error(f"Output file not found: {output_path}")
                return Design2CodeMetrics(
                    block_match=0.0, text=0.0, position=0.0, color=0.0, clip=0.0,
                    final_score=0.0, error="Output file not created",
                )

        except Exception as e:
            logger.error(f"Design2Code evaluation failed: {e}")
            return Design2CodeMetrics(
                block_match=0.0, text=0.0, position=0.0, color=0.0, clip=0.0,
                final_score=0.0, error=str(e),
            )

    finally:
        # Cleanup shared directory
        try:
            shutil.rmtree(shared_dir)
        except Exception:
            pass


def compare_metrics(
    our_metrics: Dict[str, float],
    design2code_metrics: Design2CodeMetrics,
) -> Dict[str, Any]:
    """
    Compare our CDP-based metrics with Design2Code ground truth.

    Args:
        our_metrics: Our computed metrics (visual, semantic, chromiumrl, ground_truth)
        design2code_metrics: Official Design2Code metrics

    Returns:
        Comparison dictionary with differences and correlation indicators
    """
    comparison = {
        "our_metrics": our_metrics,
        "design2code_metrics": design2code_metrics.to_dict(),
        "differences": {},
        "aligned": {},
    }

    # Map our metrics to Design2Code equivalents
    mappings = [
        ("ground_truth.ssim", "ssim", "ssim"),
        ("ground_truth.clip", "clip", "clip"),
        ("ground_truth.block_match", "block_match", "block_match"),
        ("ground_truth.text_match", "text", "text"),
        ("ground_truth.color_match", "color", "color"),
    ]

    for our_key, d2c_key, name in mappings:
        # Navigate nested dict
        our_val = our_metrics
        for part in our_key.split("."):
            our_val = our_val.get(part, {}) if isinstance(our_val, dict) else 0.0
        if not isinstance(our_val, (int, float)):
            our_val = 0.0

        d2c_val = getattr(design2code_metrics, d2c_key, 0.0) or 0.0

        diff = our_val - d2c_val
        comparison["differences"][name] = {
            "ours": our_val,
            "design2code": d2c_val,
            "difference": diff,
            "aligned": abs(diff) < 0.1,  # Within 0.1 = aligned
        }

        comparison["aligned"][name] = abs(diff) < 0.1

    # Overall alignment score
    aligned_count = sum(1 for v in comparison["aligned"].values() if v)
    comparison["alignment_score"] = aligned_count / len(comparison["aligned"])

    return comparison


# Convenience function for CLI usage
def main():
    """CLI entry point for testing."""
    import argparse

    parser = argparse.ArgumentParser(description="Design2Code Evaluation")
    parser.add_argument("--generated", required=True, help="Generated HTML file")
    parser.add_argument("--reference-image", required=True, help="Reference screenshot")
    parser.add_argument("--reference-html", help="Reference HTML (optional)")
    parser.add_argument("--output", default="-", help="Output JSON file")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    metrics = run_design2code_eval(
        generated_html=args.generated,
        reference_image_path=args.reference_image,
        reference_html_path=args.reference_html,
    )

    output = json.dumps(metrics.to_dict(), indent=2)

    if args.output == "-":
        print(output)
    else:
        with open(args.output, "w") as f:
            f.write(output)


if __name__ == "__main__":
    main()
