"""
Screenshot management for the rollout system.

Provides optimized screenshot capture, compression, and storage.
Target: <10ms serialization time with WebP compression.
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ScreenshotMetrics:
    """Metrics for screenshot operations."""

    capture_time_ms: int = 0
    resize_time_ms: int = 0
    encode_time_ms: int = 0
    total_time_ms: int = 0
    original_size_bytes: int = 0
    final_size_bytes: int = 0
    was_resized: bool = False


class ScreenshotManager:
    """
    Manages screenshot capture, compression, and storage.

    Features:
    - WebP compression for 60-70% size reduction vs PNG
    - Resize to max dimensions while preserving aspect ratio
    - Per-env directory storage
    - LRU cleanup for old screenshots
    """

    def __init__(
        self,
        max_width: int = 1280,
        max_height: int = 720,
        quality: int = 80,
        base_dir: str = "/tmp/rollout/screenshots",
        max_screenshots_per_env: int = 100,
    ):
        """
        Initialize ScreenshotManager.

        Args:
            max_width: Maximum screenshot width (resize if larger)
            max_height: Maximum screenshot height (resize if larger)
            quality: WebP quality (1-100)
            base_dir: Base directory for screenshot storage
            max_screenshots_per_env: Max screenshots per env before cleanup
        """
        self.max_width = max_width
        self.max_height = max_height
        self.quality = quality
        self.base_dir = Path(base_dir)
        self.max_screenshots_per_env = max_screenshots_per_env

        # Per-env screenshot tracking for LRU cleanup
        self._env_screenshots: Dict[int, List[Path]] = {}

        # Import PIL lazily to handle missing dependency gracefully
        self._pil_available = False
        try:
            from PIL import Image

            self._pil_available = True
        except ImportError:
            logger.warning(
                "PIL not available. Screenshot resize/compression disabled."
            )

    def _ensure_env_dir(self, env_id: int) -> Path:
        """Ensure env-specific screenshot directory exists."""
        env_dir = self.base_dir / str(env_id)
        env_dir.mkdir(parents=True, exist_ok=True)
        return env_dir

    def _resize_if_needed(self, img: "Image.Image") -> Tuple["Image.Image", bool]:
        """
        Resize image if it exceeds max dimensions.

        Preserves aspect ratio by using thumbnail (fits within bounds).

        Args:
            img: PIL Image

        Returns:
            Tuple of (resized image, was_resized flag)
        """
        if img.width <= self.max_width and img.height <= self.max_height:
            return img, False

        # Create a copy to avoid modifying original
        resized = img.copy()
        resized.thumbnail((self.max_width, self.max_height))
        return resized, True

    def _save_webp(
        self, img: "Image.Image", path: Path, quality: Optional[int] = None
    ) -> int:
        """
        Save image as WebP.

        Args:
            img: PIL Image to save
            path: Output path
            quality: Override quality (uses instance default if None)

        Returns:
            File size in bytes
        """
        q = quality if quality is not None else self.quality
        img.save(path, "WEBP", quality=q, method=4)  # method=4 is balanced
        return path.stat().st_size

    def process_png_bytes(
        self, png_bytes: bytes, env_id: int, step_id: int
    ) -> Tuple[Path, ScreenshotMetrics]:
        """
        Process PNG screenshot bytes: resize, compress, save as WebP.

        Args:
            png_bytes: Raw PNG bytes from CDP screenshot
            env_id: Environment ID for storage path
            step_id: Step ID for filename

        Returns:
            Tuple of (output path, metrics)
        """
        from PIL import Image

        metrics = ScreenshotMetrics()
        metrics.original_size_bytes = len(png_bytes)
        start_time = time.perf_counter()

        # Open PNG
        capture_start = time.perf_counter()
        img = Image.open(BytesIO(png_bytes))
        metrics.capture_time_ms = int((time.perf_counter() - capture_start) * 1000)

        # Resize if needed
        resize_start = time.perf_counter()
        img, metrics.was_resized = self._resize_if_needed(img)
        metrics.resize_time_ms = int((time.perf_counter() - resize_start) * 1000)

        # Generate output path
        env_dir = self._ensure_env_dir(env_id)
        output_path = env_dir / f"step_{step_id}.webp"

        # Save as WebP
        encode_start = time.perf_counter()
        metrics.final_size_bytes = self._save_webp(img, output_path)
        metrics.encode_time_ms = int((time.perf_counter() - encode_start) * 1000)

        metrics.total_time_ms = int((time.perf_counter() - start_time) * 1000)

        # Track for LRU cleanup
        self._track_screenshot(env_id, output_path)

        return output_path, metrics

    def _track_screenshot(self, env_id: int, path: Path) -> None:
        """Track screenshot for LRU cleanup."""
        if env_id not in self._env_screenshots:
            self._env_screenshots[env_id] = []

        self._env_screenshots[env_id].append(path)

        # Cleanup if over limit
        screenshots = self._env_screenshots[env_id]
        if len(screenshots) > self.max_screenshots_per_env:
            self._cleanup_oldest(env_id)

    def _cleanup_oldest(self, env_id: int, keep: int = None) -> int:
        """
        Remove oldest screenshots for an env.

        Args:
            env_id: Environment ID
            keep: Number to keep (defaults to max_screenshots_per_env // 2)

        Returns:
            Number of files removed
        """
        if keep is None:
            keep = self.max_screenshots_per_env // 2

        screenshots = self._env_screenshots.get(env_id, [])
        if len(screenshots) <= keep:
            return 0

        # Remove oldest (first in list)
        to_remove = screenshots[: len(screenshots) - keep]
        removed = 0

        for path in to_remove:
            try:
                if path.exists():
                    path.unlink()
                    removed += 1
            except OSError as e:
                logger.warning(f"Failed to remove screenshot {path}: {e}")

        # Update tracking
        self._env_screenshots[env_id] = screenshots[len(to_remove) :]
        return removed

    def cleanup_env(self, env_id: int) -> int:
        """
        Remove all screenshots for an env (e.g., on episode end).

        Args:
            env_id: Environment ID

        Returns:
            Number of files removed
        """
        screenshots = self._env_screenshots.get(env_id, [])
        removed = 0

        for path in screenshots:
            try:
                if path.exists():
                    path.unlink()
                    removed += 1
            except OSError as e:
                logger.warning(f"Failed to remove screenshot {path}: {e}")

        self._env_screenshots[env_id] = []

        # Try to remove the env directory if empty
        env_dir = self.base_dir / str(env_id)
        try:
            if env_dir.exists():
                env_dir.rmdir()
        except OSError:
            pass  # Not empty or other error

        return removed

    def cleanup_all(self) -> int:
        """
        Remove all screenshots.

        Returns:
            Number of files removed
        """
        total_removed = 0
        for env_id in list(self._env_screenshots.keys()):
            total_removed += self.cleanup_env(env_id)
        return total_removed

    def get_stats(self) -> dict:
        """Get current statistics."""
        total_screenshots = sum(
            len(paths) for paths in self._env_screenshots.values()
        )
        return {
            "total_screenshots": total_screenshots,
            "envs_tracked": len(self._env_screenshots),
            "max_per_env": self.max_screenshots_per_env,
        }


async def capture_screenshot_cdp(
    cdp_connection,
    format: str = "png",
    quality: int = 100,
) -> bytes:
    """
    Capture screenshot via CDP.

    Args:
        cdp_connection: CDP connection object with send method
        format: Output format ("png" or "jpeg")
        quality: Quality for jpeg (ignored for png)

    Returns:
        Screenshot bytes
    """
    import base64

    params = {"format": format}
    if format == "jpeg":
        params["quality"] = quality

    result = await cdp_connection.send("Page.captureScreenshot", params)
    return base64.b64decode(result["data"])


class AsyncScreenshotManager(ScreenshotManager):
    """
    Async version of ScreenshotManager.

    Provides async methods for use in async contexts.
    """

    async def capture_and_save(
        self,
        cdp_connection,
        env_id: int,
        step_id: int,
    ) -> Tuple[Path, ScreenshotMetrics]:
        """
        Capture screenshot from CDP and save as optimized WebP.

        Args:
            cdp_connection: CDP connection for screenshot capture
            env_id: Environment ID
            step_id: Step ID

        Returns:
            Tuple of (output path, metrics)
        """
        # Capture PNG from CDP
        png_bytes = await capture_screenshot_cdp(cdp_connection)

        # Process in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.process_png_bytes, png_bytes, env_id, step_id
        )

    async def cleanup_env_async(self, env_id: int) -> int:
        """Async wrapper for cleanup_env."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.cleanup_env, env_id)


def create_screenshot_manager(config) -> AsyncScreenshotManager:
    """
    Create screenshot manager from RolloutConfig.

    Args:
        config: RolloutConfig instance

    Returns:
        Configured AsyncScreenshotManager
    """
    return AsyncScreenshotManager(
        max_width=config.screenshot_max_width,
        max_height=config.screenshot_max_height,
        quality=config.screenshot_quality,
    )
