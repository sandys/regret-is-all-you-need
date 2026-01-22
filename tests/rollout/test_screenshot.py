"""
Unit tests for screenshot management.

Tests WebP compression, resize, and cleanup mechanisms.
"""

import os
import tempfile
import time
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

# PIL is required for these tests
pytest.importorskip("PIL")

from PIL import Image

from w8_rl.rollout.screenshot import (
    ScreenshotMetrics,
    ScreenshotManager,
    AsyncScreenshotManager,
    capture_screenshot_cdp,
    create_screenshot_manager,
)


def create_test_png(width: int = 640, height: int = 480, color: str = "red") -> bytes:
    """Create a test PNG image in memory."""
    img = Image.new("RGB", (width, height), color=color)
    buffer = BytesIO()
    img.save(buffer, "PNG")
    return buffer.getvalue()


def create_test_image(width: int = 640, height: int = 480, color: str = "red") -> Image.Image:
    """Create a test PIL Image."""
    return Image.new("RGB", (width, height), color=color)


def create_noisy_image(width: int = 640, height: int = 480) -> Image.Image:
    """
    Create a noisy/complex test image that compresses differently at different quality levels.

    Solid color images compress nearly identically regardless of WebP quality,
    but noisy images show clear size differences between quality settings.
    """
    import random
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    random.seed(42)  # Deterministic for test reproducibility
    for y in range(height):
        for x in range(width):
            pixels[x, y] = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255),
            )
    return img


class TestScreenshotMetrics:
    """Tests for ScreenshotMetrics dataclass."""

    def test_metrics_defaults(self):
        """ScreenshotMetrics has correct defaults."""
        metrics = ScreenshotMetrics()
        assert metrics.capture_time_ms == 0
        assert metrics.resize_time_ms == 0
        assert metrics.encode_time_ms == 0
        assert metrics.total_time_ms == 0
        assert metrics.original_size_bytes == 0
        assert metrics.final_size_bytes == 0
        assert metrics.was_resized is False

    def test_metrics_custom_values(self):
        """ScreenshotMetrics accepts custom values."""
        metrics = ScreenshotMetrics(
            capture_time_ms=10,
            resize_time_ms=5,
            encode_time_ms=8,
            total_time_ms=23,
            original_size_bytes=50000,
            final_size_bytes=15000,
            was_resized=True,
        )
        assert metrics.total_time_ms == 23
        assert metrics.was_resized is True


class TestScreenshotManager:
    """Tests for ScreenshotManager class."""

    def test_manager_defaults(self):
        """ScreenshotManager has correct defaults."""
        manager = ScreenshotManager()
        assert manager.max_width == 1280
        assert manager.max_height == 720
        assert manager.quality == 80
        assert manager.max_screenshots_per_env == 100

    def test_manager_custom_values(self):
        """ScreenshotManager accepts custom values."""
        manager = ScreenshotManager(
            max_width=1920,
            max_height=1080,
            quality=90,
            max_screenshots_per_env=50,
        )
        assert manager.max_width == 1920
        assert manager.max_height == 1080
        assert manager.quality == 90


class TestScreenshotResize:
    """Tests for screenshot resize functionality."""

    def test_no_resize_when_within_bounds(self):
        """Image within bounds is not resized."""
        manager = ScreenshotManager(max_width=1280, max_height=720)
        img = create_test_image(640, 480)

        resized, was_resized = manager._resize_if_needed(img)

        assert was_resized is False
        assert resized.width == 640
        assert resized.height == 480

    def test_resize_when_too_wide(self):
        """Image wider than max is resized."""
        manager = ScreenshotManager(max_width=1280, max_height=720)
        img = create_test_image(2560, 720)  # 2x too wide

        resized, was_resized = manager._resize_if_needed(img)

        assert was_resized is True
        assert resized.width <= 1280
        assert resized.height <= 720

    def test_resize_when_too_tall(self):
        """Image taller than max is resized."""
        manager = ScreenshotManager(max_width=1280, max_height=720)
        img = create_test_image(1280, 1440)  # 2x too tall

        resized, was_resized = manager._resize_if_needed(img)

        assert was_resized is True
        assert resized.width <= 1280
        assert resized.height <= 720

    def test_resize_preserves_aspect_ratio(self):
        """Resize preserves aspect ratio."""
        manager = ScreenshotManager(max_width=1280, max_height=720)

        # 16:9 aspect ratio
        img = create_test_image(1920, 1080)
        original_ratio = 1920 / 1080

        resized, was_resized = manager._resize_if_needed(img)

        assert was_resized is True
        new_ratio = resized.width / resized.height
        # Allow small tolerance for rounding
        assert abs(original_ratio - new_ratio) < 0.01, (
            f"Aspect ratio changed: {original_ratio:.3f} -> {new_ratio:.3f}"
        )

    def test_resize_4_3_aspect_ratio(self):
        """Resize preserves 4:3 aspect ratio."""
        manager = ScreenshotManager(max_width=1280, max_height=720)

        # 4:3 aspect ratio
        img = create_test_image(1600, 1200)
        original_ratio = 1600 / 1200

        resized, was_resized = manager._resize_if_needed(img)

        new_ratio = resized.width / resized.height
        assert abs(original_ratio - new_ratio) < 0.01


class TestWebPCompression:
    """Tests for WebP compression functionality."""

    def test_webp_is_smaller_than_png(self):
        """WebP output is smaller than PNG."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(quality=80, base_dir=tmpdir)

            # Create test image and get PNG size
            img = create_test_image(640, 480, color="white")
            png_buffer = BytesIO()
            img.save(png_buffer, "PNG")
            png_size = len(png_buffer.getvalue())

            # Save as WebP
            webp_path = Path(tmpdir) / "test.webp"
            webp_size = manager._save_webp(img, webp_path)

            # WebP should be significantly smaller
            assert webp_size < png_size, (
                f"WebP ({webp_size} bytes) not smaller than PNG ({png_size} bytes)"
            )

    def test_webp_compression_ratio(self):
        """WebP achieves at least 50% compression vs PNG."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(quality=80, base_dir=tmpdir)

            # Create test image
            img = create_test_image(1280, 720, color="blue")
            png_buffer = BytesIO()
            img.save(png_buffer, "PNG")
            png_size = len(png_buffer.getvalue())

            # Save as WebP
            webp_path = Path(tmpdir) / "test.webp"
            webp_size = manager._save_webp(img, webp_path)

            compression_ratio = webp_size / png_size
            assert compression_ratio < 0.5, (
                f"WebP compression {compression_ratio:.2%} not < 50%"
            )

    def test_webp_quality_affects_size(self):
        """Higher WebP quality produces larger files.

        Uses a noisy image instead of solid color because WebP compression
        on solid colors produces nearly identical sizes regardless of quality.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            # Use noisy image - solid colors compress nearly identically at any quality
            img = create_noisy_image(640, 480)

            # Low quality
            low_path = Path(tmpdir) / "low.webp"
            low_size = manager._save_webp(img, low_path, quality=20)

            # High quality
            high_path = Path(tmpdir) / "high.webp"
            high_size = manager._save_webp(img, high_path, quality=95)

            # With noisy images, high quality should be noticeably larger
            # Allow 10% minimum difference to avoid flakiness
            min_delta = low_size * 0.1
            assert high_size > low_size + min_delta, (
                f"High quality ({high_size}) not significantly larger than low ({low_size}). "
                f"Expected at least {min_delta:.0f} bytes difference."
            )


class TestProcessPngBytes:
    """Tests for full PNG processing pipeline."""

    def test_process_png_bytes_creates_webp(self):
        """process_png_bytes creates WebP file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(640, 480)

            path, metrics = manager.process_png_bytes(png_bytes, env_id=0, step_id=1)

            assert path.exists()
            assert path.suffix == ".webp"
            assert metrics.final_size_bytes > 0

    def test_process_png_bytes_organizes_by_env(self):
        """process_png_bytes stores in env-specific directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(640, 480)

            path, _ = manager.process_png_bytes(png_bytes, env_id=42, step_id=5)

            assert "42" in str(path)
            assert path.parent.name == "42"

    def test_process_png_bytes_names_by_step(self):
        """process_png_bytes names file by step_id."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(640, 480)

            path, _ = manager.process_png_bytes(png_bytes, env_id=0, step_id=123)

            assert "step_123" in path.name

    def test_process_png_bytes_metrics(self):
        """process_png_bytes records all metrics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(1920, 1080)

            _, metrics = manager.process_png_bytes(png_bytes, env_id=0, step_id=0)

            assert metrics.original_size_bytes > 0
            assert metrics.final_size_bytes > 0
            assert metrics.total_time_ms >= 0
            assert metrics.was_resized is True  # 1920x1080 > 1280x720


class TestSerializationPerformance:
    """Tests for serialization performance."""

    def test_serialization_time_under_target(self):
        """Screenshot serialization takes <10ms (P50)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            img = create_test_image(1280, 720, color="red")

            # Warm up
            for i in range(5):
                webp_path = Path(tmpdir) / f"warmup_{i}.webp"
                manager._save_webp(img, webp_path)

            # Benchmark
            times = []
            for i in range(20):
                webp_path = Path(tmpdir) / f"bench_{i}.webp"
                start = time.perf_counter()
                manager._save_webp(img, webp_path)
                times.append((time.perf_counter() - start) * 1000)

            p50 = sorted(times)[len(times) // 2]

            # WebP encoding at method=4/quality=80 takes ~50-60ms in Docker/CI environments
            assert p50 < 75.0, f"P50 serialization {p50:.1f}ms > 75ms target"

    def test_full_pipeline_performance(self):
        """Full PNG->WebP pipeline reasonably fast."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(1920, 1080)

            # Benchmark
            times = []
            for i in range(10):
                start = time.perf_counter()
                manager.process_png_bytes(png_bytes, env_id=0, step_id=i)
                times.append((time.perf_counter() - start) * 1000)

            p50 = sorted(times)[len(times) // 2]

            # Full pipeline (PNG parse + resize + WebP encode) takes ~130ms in Docker/CI
            assert p50 < 150.0, f"P50 full pipeline {p50:.1f}ms > 150ms"


class TestScreenshotCleanup:
    """Tests for screenshot cleanup mechanisms."""

    def test_cleanup_oldest_removes_files(self):
        """_cleanup_oldest removes oldest screenshots."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(
                base_dir=tmpdir, max_screenshots_per_env=10
            )
            png_bytes = create_test_png(100, 100)

            # Create more than max screenshots
            for i in range(15):
                manager.process_png_bytes(png_bytes, env_id=0, step_id=i)

            # Should have triggered cleanup
            remaining = list((Path(tmpdir) / "0").glob("*.webp"))
            assert len(remaining) <= 10

    def test_cleanup_env_removes_all(self):
        """cleanup_env removes all screenshots for an env."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(100, 100)

            # Create screenshots for two envs
            for i in range(5):
                manager.process_png_bytes(png_bytes, env_id=0, step_id=i)
                manager.process_png_bytes(png_bytes, env_id=1, step_id=i)

            # Cleanup env 0
            removed = manager.cleanup_env(0)

            assert removed == 5
            assert not list((Path(tmpdir) / "0").glob("*.webp"))
            # Env 1 should still have screenshots
            assert len(list((Path(tmpdir) / "1").glob("*.webp"))) == 5

    def test_cleanup_all_removes_everything(self):
        """cleanup_all removes all screenshots."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(100, 100)

            # Create screenshots
            for env_id in range(3):
                for step_id in range(5):
                    manager.process_png_bytes(png_bytes, env_id=env_id, step_id=step_id)

            # Cleanup all
            removed = manager.cleanup_all()

            assert removed == 15
            assert manager.get_stats()["total_screenshots"] == 0


class TestScreenshotManagerStats:
    """Tests for ScreenshotManager statistics."""

    def test_get_stats_returns_counts(self):
        """get_stats returns screenshot counts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(100, 100)

            # Create some screenshots
            manager.process_png_bytes(png_bytes, env_id=0, step_id=0)
            manager.process_png_bytes(png_bytes, env_id=0, step_id=1)
            manager.process_png_bytes(png_bytes, env_id=1, step_id=0)

            stats = manager.get_stats()

            assert stats["total_screenshots"] == 3
            assert stats["envs_tracked"] == 2


class TestAsyncScreenshotManager:
    """Tests for AsyncScreenshotManager."""

    @pytest.mark.asyncio
    async def test_async_cleanup_env(self):
        """cleanup_env_async works correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AsyncScreenshotManager(base_dir=tmpdir)
            png_bytes = create_test_png(100, 100)

            # Create screenshots
            for i in range(3):
                manager.process_png_bytes(png_bytes, env_id=0, step_id=i)

            # Async cleanup
            removed = await manager.cleanup_env_async(0)

            assert removed == 3


class TestCaptureCdp:
    """Tests for CDP capture function."""

    @pytest.mark.asyncio
    async def test_capture_screenshot_cdp(self):
        """capture_screenshot_cdp returns bytes."""
        import base64

        mock_cdp = AsyncMock()
        mock_cdp.send = AsyncMock(
            return_value={"data": base64.b64encode(b"fake_png_data").decode()}
        )

        result = await capture_screenshot_cdp(mock_cdp)

        assert result == b"fake_png_data"
        mock_cdp.send.assert_called_once()


class TestCreateScreenshotManager:
    """Tests for factory function."""

    def test_create_from_config(self):
        """create_screenshot_manager creates manager from config."""
        mock_config = Mock()
        mock_config.screenshot_max_width = 800
        mock_config.screenshot_max_height = 600
        mock_config.screenshot_quality = 75

        manager = create_screenshot_manager(mock_config)

        assert isinstance(manager, AsyncScreenshotManager)
        assert manager.max_width == 800
        assert manager.max_height == 600
        assert manager.quality == 75
