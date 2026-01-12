"""
Unit tests for policy backend abstraction.

Tests GeminiBackend, LocalVLMBackend, rate limiting, and factory function.
"""

import asyncio
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch, MagicMock

import pytest

from swe_rl.rollout.config import FlowConfig, RolloutConfig
from swe_rl.rollout.messages import ActionSpec, ActionType, ObsRef, ObsReady
from swe_rl.rollout.policy_backend import (
    BackendMetrics,
    RateLimiter,
    PolicyBackend,
    GeminiBackend,
    LocalVLMBackend,
    RateLimitError,
    create_backend,
)


def create_mock_obs(
    env_id: int = 0,
    epoch: int = 0,
    step_id: int = 0,
    screenshot_path: str = "/tmp/test.webp",
) -> ObsReady:
    """Create mock ObsReady for testing."""
    obs_ref = ObsRef(
        env_id=env_id,
        episode_epoch=epoch,
        step_id=step_id,
        screenshot_path=screenshot_path,
        url="http://localhost:8000",
    )
    return ObsReady(
        env_id=env_id,
        episode_epoch=epoch,
        step_id=step_id,
        obs_ref=obs_ref,
    )


class TestBackendMetrics:
    """Tests for BackendMetrics dataclass."""

    def test_metrics_defaults(self):
        """BackendMetrics has correct defaults."""
        metrics = BackendMetrics()
        assert metrics.total_requests == 0
        assert metrics.successful_requests == 0
        assert metrics.failed_requests == 0
        assert metrics.rate_limit_waits == 0
        assert metrics.latencies == []

    def test_record_request_success(self):
        """record_request tracks successful requests."""
        metrics = BackendMetrics()
        metrics.record_request(latency_ms=100, success=True)

        assert metrics.total_requests == 1
        assert metrics.successful_requests == 1
        assert metrics.failed_requests == 0
        assert 100 in metrics.latencies

    def test_record_request_failure(self):
        """record_request tracks failed requests."""
        metrics = BackendMetrics()
        metrics.record_request(latency_ms=50, success=False)

        assert metrics.total_requests == 1
        assert metrics.successful_requests == 0
        assert metrics.failed_requests == 1

    def test_get_p50_latency(self):
        """get_p50_latency returns median."""
        metrics = BackendMetrics()
        for latency in [10, 20, 30, 40, 50]:
            metrics.record_request(latency, True)

        p50 = metrics.get_p50_latency()
        assert p50 == 30  # Median of 10, 20, 30, 40, 50

    def test_get_p95_latency(self):
        """get_p95_latency returns 95th percentile."""
        metrics = BackendMetrics()
        for i in range(100):
            metrics.record_request(i, True)

        p95 = metrics.get_p95_latency()
        assert 94 <= p95 <= 95  # Should be around 95

    def test_latencies_capped_at_1000(self):
        """Latencies list is capped at 1000."""
        metrics = BackendMetrics()
        for i in range(1500):
            metrics.record_request(i, True)

        assert len(metrics.latencies) == 1000


class TestRateLimiter:
    """Tests for RateLimiter."""

    @pytest.mark.asyncio
    async def test_rate_limiter_concurrent_limit(self):
        """RateLimiter respects concurrent limit."""
        limiter = RateLimiter(max_concurrent=2, rpm_limit=100)
        concurrent = []
        max_concurrent = 0

        async def task():
            nonlocal max_concurrent
            await limiter.acquire()
            concurrent.append(1)
            max_concurrent = max(max_concurrent, len(concurrent))
            await asyncio.sleep(0.05)
            concurrent.pop()
            limiter.release()

        # Run 5 tasks with max_concurrent=2
        await asyncio.gather(*[task() for _ in range(5)])

        assert max_concurrent <= 2, f"Max concurrent {max_concurrent} > limit 2"

    @pytest.mark.asyncio
    async def test_rate_limiter_tracks_rpm(self):
        """RateLimiter tracks requests per minute."""
        limiter = RateLimiter(max_concurrent=10, rpm_limit=100)

        for _ in range(5):
            await limiter.acquire()
            limiter.release()

        assert len(limiter._request_times) == 5


class TestGeminiBackend:
    """Tests for GeminiBackend."""

    @pytest.mark.asyncio
    async def test_gemini_backend_respects_rate_limits(self):
        """GeminiBackend respects rate limits."""
        config = FlowConfig(gemini_max_concurrent=2, gemini_rpm_limit=10)
        backend = GeminiBackend(config)

        concurrent = []
        max_concurrent = 0

        async def mock_gemini_call(obs):
            nonlocal max_concurrent
            concurrent.append(1)
            max_concurrent = max(max_concurrent, len(concurrent))
            await asyncio.sleep(0.05)
            concurrent.pop()
            return ActionSpec(type=ActionType.NOOP)

        backend._call_gemini = mock_gemini_call

        # Create temp screenshot file
        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(b"fake image data")
            screenshot_path = f.name

        try:
            obs_list = [
                create_mock_obs(i, screenshot_path=screenshot_path)
                for i in range(5)
            ]
            await backend.infer(obs_list)

            assert max_concurrent <= 2
        finally:
            Path(screenshot_path).unlink()

    @pytest.mark.asyncio
    async def test_gemini_backend_retries_on_rate_limit(self):
        """GeminiBackend retries on RateLimitError."""
        config = FlowConfig(gemini_max_concurrent=1, gemini_rpm_limit=100)
        backend = GeminiBackend(config, max_retries=3, base_retry_delay_s=0.01)

        call_count = 0

        async def mock_gemini_call(obs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError("429")
            return ActionSpec(type=ActionType.CLICK, x=100, y=200)

        backend._call_gemini = mock_gemini_call

        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(b"fake")
            screenshot_path = f.name

        try:
            obs = create_mock_obs(screenshot_path=screenshot_path)
            results = await backend.infer([obs])

            assert call_count == 3
            assert results[0].action.type == ActionType.CLICK
        finally:
            Path(screenshot_path).unlink()

    @pytest.mark.asyncio
    async def test_gemini_backend_returns_noop_on_max_retries(self):
        """GeminiBackend returns NOOP after max retries."""
        config = FlowConfig(gemini_max_concurrent=1, gemini_rpm_limit=100)
        backend = GeminiBackend(config, max_retries=2, base_retry_delay_s=0.01)

        async def mock_gemini_call(obs):
            raise RateLimitError("429")

        backend._call_gemini = mock_gemini_call

        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(b"fake")
            screenshot_path = f.name

        try:
            obs = create_mock_obs(screenshot_path=screenshot_path)
            results = await backend.infer([obs])

            assert results[0].action.type == ActionType.NOOP
        finally:
            Path(screenshot_path).unlink()

    @pytest.mark.asyncio
    async def test_gemini_backend_preserves_ids(self):
        """GeminiBackend preserves env_id, epoch, step_id."""
        config = FlowConfig()
        backend = GeminiBackend(config)

        async def mock_gemini_call(obs):
            return ActionSpec(type=ActionType.NOOP)

        backend._call_gemini = mock_gemini_call

        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(b"fake")
            screenshot_path = f.name

        try:
            obs = create_mock_obs(env_id=5, epoch=10, step_id=7, screenshot_path=screenshot_path)
            results = await backend.infer([obs])

            assert results[0].env_id == 5
            assert results[0].episode_epoch == 10
            assert results[0].step_id == 7
        finally:
            Path(screenshot_path).unlink()

    def test_gemini_backend_records_metrics(self):
        """GeminiBackend records metrics correctly."""
        config = FlowConfig()
        backend = GeminiBackend(config)

        # Record some metrics manually
        backend.metrics.record_request(100, True)
        backend.metrics.record_request(200, True)
        backend.metrics.record_request(50, False)

        metrics = backend.get_metrics()
        assert metrics.total_requests == 3
        assert metrics.successful_requests == 2
        assert metrics.failed_requests == 1

    def test_gemini_backend_parse_response(self):
        """GeminiBackend parses JSON response correctly."""
        config = FlowConfig()
        backend = GeminiBackend(config)

        # Valid click action
        action = backend._parse_response('{"type": "click", "x": 100, "y": 200}')
        assert action.type == ActionType.CLICK
        assert action.x == 100
        assert action.y == 200

        # Valid type action
        action = backend._parse_response('{"type": "type", "text": "hello"}')
        assert action.type == ActionType.TYPE
        assert action.text == "hello"

        # Invalid response returns NOOP
        action = backend._parse_response("invalid json")
        assert action.type == ActionType.NOOP

    def test_gemini_backend_parse_embedded_json(self):
        """GeminiBackend extracts JSON from text."""
        config = FlowConfig()
        backend = GeminiBackend(config)

        # JSON embedded in explanation
        response = 'Based on the screenshot, I will click on the button: {"type": "click", "x": 50, "y": 100}'
        action = backend._parse_response(response)
        assert action.type == ActionType.CLICK
        assert action.x == 50


class TestLocalVLMBackend:
    """Tests for LocalVLMBackend."""

    @pytest.mark.asyncio
    async def test_local_vlm_concurrent_requests(self):
        """LocalVLMBackend sends concurrent requests."""
        config = FlowConfig(local_vlm_max_concurrent=4)
        backend = LocalVLMBackend("http://localhost:8000", config)

        request_times = []

        async def mock_vllm_call(obs):
            request_times.append(time.monotonic())
            await asyncio.sleep(0.1)
            return ActionSpec(type=ActionType.CLICK, x=100, y=200)

        backend._call_vllm = mock_vllm_call

        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(b"fake")
            screenshot_path = f.name

        try:
            obs_list = [
                create_mock_obs(i, screenshot_path=screenshot_path)
                for i in range(4)
            ]

            start = time.monotonic()
            await backend.infer(obs_list)
            elapsed = time.monotonic() - start

            # 4 requests with 0.1s each, concurrent should take ~0.1s not 0.4s
            assert elapsed < 0.3, f"Requests not concurrent, took {elapsed:.2f}s"
        finally:
            Path(screenshot_path).unlink()

    @pytest.mark.asyncio
    async def test_local_vlm_returns_noop_on_error(self):
        """LocalVLMBackend returns NOOP on error."""
        config = FlowConfig()
        backend = LocalVLMBackend("http://localhost:8000", config)

        async def mock_vllm_call(obs):
            raise RuntimeError("Connection failed")

        backend._call_vllm = mock_vllm_call

        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(b"fake")
            screenshot_path = f.name

        try:
            obs = create_mock_obs(screenshot_path=screenshot_path)
            results = await backend.infer([obs])

            assert results[0].action.type == ActionType.NOOP
        finally:
            Path(screenshot_path).unlink()

    @pytest.mark.asyncio
    async def test_local_vlm_preserves_ids(self):
        """LocalVLMBackend preserves env_id, epoch, step_id."""
        config = FlowConfig()
        backend = LocalVLMBackend("http://localhost:8000", config)

        async def mock_vllm_call(obs):
            return ActionSpec(type=ActionType.SCROLL, direction="down", amount=100)

        backend._call_vllm = mock_vllm_call

        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            f.write(b"fake")
            screenshot_path = f.name

        try:
            obs = create_mock_obs(env_id=3, epoch=7, step_id=15, screenshot_path=screenshot_path)
            results = await backend.infer([obs])

            assert results[0].env_id == 3
            assert results[0].episode_epoch == 7
            assert results[0].step_id == 15
        finally:
            Path(screenshot_path).unlink()

    def test_local_vlm_parse_response(self):
        """LocalVLMBackend parses JSON response."""
        config = FlowConfig()
        backend = LocalVLMBackend("http://localhost:8000", config)

        action = backend._parse_response('{"type": "scroll", "direction": "up", "amount": 200}')
        assert action.type == ActionType.SCROLL
        assert action.direction == "up"
        assert action.amount == 200


class TestCreateBackend:
    """Tests for create_backend factory function."""

    def test_create_gemini_backend(self):
        """create_backend creates GeminiBackend for 'gemini'."""
        config = RolloutConfig(backend="gemini")
        backend = create_backend(config, "node-123")

        assert isinstance(backend, GeminiBackend)

    def test_create_local_vlm_backend(self):
        """create_backend creates LocalVLMBackend for 'local_vlm'."""
        config = RolloutConfig(backend="local_vlm", vllm_url="http://vllm:9000")
        backend = create_backend(config, "node-123")

        assert isinstance(backend, LocalVLMBackend)
        assert backend.vllm_url == "http://vllm:9000"

    def test_create_backend_unknown_raises(self):
        """create_backend raises for unknown backend."""
        config = RolloutConfig()
        config.backend = "unknown"  # type: ignore

        with pytest.raises(ValueError, match="Unknown backend"):
            create_backend(config, "node-123")


class TestPolicyBackendInterface:
    """Tests that backends implement PolicyBackend interface."""

    def test_gemini_backend_is_policy_backend(self):
        """GeminiBackend is a PolicyBackend."""
        config = FlowConfig()
        backend = GeminiBackend(config)

        assert isinstance(backend, PolicyBackend)
        assert hasattr(backend, "infer")
        assert hasattr(backend, "get_metrics")

    def test_local_vlm_backend_is_policy_backend(self):
        """LocalVLMBackend is a PolicyBackend."""
        config = FlowConfig()
        backend = LocalVLMBackend("http://localhost:8000", config)

        assert isinstance(backend, PolicyBackend)
        assert hasattr(backend, "infer")
        assert hasattr(backend, "get_metrics")


# Integration tests (require real APIs)
class TestIntegration:
    """Integration tests that require real API access."""

    @pytest.mark.integration
    @pytest.mark.requires_gemini
    @pytest.mark.asyncio
    async def test_gemini_backend_real_call(self):
        """GeminiBackend makes real API call (uses quota!)."""
        config = FlowConfig()
        backend = GeminiBackend(config)

        # Create real screenshot
        from PIL import Image

        with tempfile.NamedTemporaryFile(suffix=".webp", delete=False) as f:
            img = Image.new("RGB", (640, 480), color="white")
            img.save(f.name, "WEBP")
            screenshot_path = f.name

        try:
            obs = create_mock_obs(screenshot_path=screenshot_path)
            results = await backend.infer([obs])

            assert len(results) == 1
            assert results[0].action.type in [
                ActionType.CLICK,
                ActionType.TYPE,
                ActionType.SCROLL,
                ActionType.NAVIGATE,
                ActionType.FINISH,
                ActionType.NOOP,
            ]
        finally:
            Path(screenshot_path).unlink()
