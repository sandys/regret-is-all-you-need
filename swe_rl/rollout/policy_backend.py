"""
Policy backend abstraction for inference.

Provides switchable backends for action inference:
- GeminiBackend: Google Gemini API via Vertex AI
- LocalVLMBackend: Local VLM via vLLM server

Both backends support concurrent requests with rate limiting.
"""

import asyncio
import base64
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from swe_rl.rollout.config import FlowConfig, RolloutConfig
from swe_rl.rollout.messages import ActionSpec, ActionType, ObsReady, ActionReady

logger = logging.getLogger(__name__)


@dataclass
class BackendMetrics:
    """Metrics for backend operations."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    timeouts: int = 0
    rate_limit_waits: int = 0
    total_latency_ms: int = 0
    latencies: List[int] = field(default_factory=list)

    def record_request(self, latency_ms: int, success: bool) -> None:
        """Record a request."""
        self.total_requests += 1
        self.total_latency_ms += latency_ms
        self.latencies.append(latency_ms)
        # Keep only last 1000 latencies
        if len(self.latencies) > 1000:
            self.latencies = self.latencies[-1000:]

        if success:
            self.successful_requests += 1
        else:
            self.failed_requests += 1

    def get_p50_latency(self) -> int:
        """Get P50 latency in ms."""
        if not self.latencies:
            return 0
        sorted_latencies = sorted(self.latencies)
        return sorted_latencies[len(sorted_latencies) // 2]

    def get_p95_latency(self) -> int:
        """Get P95 latency in ms."""
        if not self.latencies:
            return 0
        sorted_latencies = sorted(self.latencies)
        idx = int(len(sorted_latencies) * 0.95)
        return sorted_latencies[min(idx, len(sorted_latencies) - 1)]


class RateLimiter:
    """
    Token bucket rate limiter.

    Allows bursts up to max_concurrent while respecting rpm_limit.

    NOTE: Semaphore and Lock are created lazily to avoid pickling issues
    when this object is serialized by Ray (Issue 2F fix).
    """

    def __init__(self, max_concurrent: int, rpm_limit: int):
        """
        Initialize rate limiter.

        Args:
            max_concurrent: Max concurrent requests
            rpm_limit: Requests per minute limit
        """
        self._max_concurrent = max_concurrent
        self.rpm_limit = rpm_limit
        self._request_times: List[float] = []
        # Created lazily to avoid pickling issues (Issue 2F fix)
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._lock: Optional[asyncio.Lock] = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Get or create semaphore (lazy initialization for pickling)."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        return self._semaphore

    def _get_lock(self) -> asyncio.Lock:
        """Get or create lock (lazy initialization for pickling)."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def acquire(self) -> None:
        """Acquire a rate limit slot."""
        await self._get_semaphore().acquire()

        # Check RPM limit
        async with self._get_lock():
            now = time.monotonic()
            # Remove requests older than 60 seconds
            self._request_times = [
                t for t in self._request_times if now - t < 60.0
            ]

            if len(self._request_times) >= self.rpm_limit:
                # Wait until oldest request is >60s old
                oldest = self._request_times[0]
                wait_time = 60.0 - (now - oldest)
                if wait_time > 0:
                    logger.debug(f"Rate limit reached, waiting {wait_time:.1f}s")
                    await asyncio.sleep(wait_time)

            self._request_times.append(time.monotonic())

    def release(self) -> None:
        """Release a rate limit slot."""
        self._get_semaphore().release()


class PolicyBackend(ABC):
    """
    Abstract base class for policy inference backends.

    Subclasses implement specific backend logic (Gemini, vLLM, etc.).
    """

    @abstractmethod
    async def infer(self, observations: List[ObsReady]) -> List[ActionReady]:
        """
        Infer actions for observations.

        Backend loads screenshots from local paths (locality matters).

        Args:
            observations: List of ObsReady with screenshot paths

        Returns:
            List of ActionReady with actions for each observation
        """
        pass

    @abstractmethod
    def get_metrics(self) -> BackendMetrics:
        """Get backend metrics."""
        pass


class GeminiBackend(PolicyBackend):
    """
    Google Gemini API backend via Vertex AI.

    Features:
    - Concurrent requests with rate limiting
    - Exponential backoff on 429/503 errors
    - Screenshot loading from local paths
    """

    def __init__(
        self,
        config: FlowConfig,
        model: str = "gemini-2.0-flash",
        project_id: Optional[str] = None,
        location: str = "us-central1",
        max_retries: int = 3,
        base_retry_delay_s: float = 1.0,
    ):
        """
        Initialize Gemini backend.

        Args:
            config: FlowConfig with rate limits
            model: Gemini model name
            project_id: GCP project ID (from env if None)
            location: GCP region
            max_retries: Max retries on rate limit errors
            base_retry_delay_s: Base delay for exponential backoff
        """
        self.config = config
        self.model = model
        self.project_id = project_id
        self.location = location
        self.max_retries = max_retries
        self.base_retry_delay_s = base_retry_delay_s

        self.rate_limiter = RateLimiter(
            max_concurrent=config.gemini_max_concurrent,
            rpm_limit=config.gemini_rpm_limit,
        )
        self.metrics = BackendMetrics()

        # Lazy initialization of Vertex AI client
        self._client = None

    def _get_client(self):
        """Get or create Vertex AI client."""
        if self._client is None:
            import vertexai
            from vertexai.generative_models import GenerativeModel

            project = self.project_id
            if project is None:
                import os

                project = os.environ.get("GOOGLE_CLOUD_PROJECT")

            vertexai.init(project=project, location=self.location)
            self._client = GenerativeModel(self.model)

        return self._client

    async def infer(self, observations: List[ObsReady]) -> List[ActionReady]:
        """Infer actions using Gemini API."""
        tasks = [self._infer_single(obs) for obs in observations]
        return await asyncio.gather(*tasks)

    async def _infer_single(self, obs: ObsReady) -> ActionReady:
        """Infer action for single observation."""
        start_time = time.monotonic()
        success = False

        try:
            await self.rate_limiter.acquire()

            for attempt in range(self.max_retries):
                try:
                    action = await self._call_gemini(obs)
                    success = True
                    return ActionReady(
                        env_id=obs.env_id,
                        episode_epoch=obs.episode_epoch,
                        step_id=obs.step_id,
                        action=action,
                    )
                except RateLimitError:
                    self.metrics.rate_limit_waits += 1
                    delay = self.base_retry_delay_s * (2 ** attempt)
                    logger.warning(
                        f"Rate limited, retry {attempt + 1}/{self.max_retries} "
                        f"in {delay:.1f}s"
                    )
                    await asyncio.sleep(delay)

            # All retries failed, return NOOP
            logger.error(f"Gemini inference failed after {self.max_retries} retries")
            return ActionReady(
                env_id=obs.env_id,
                episode_epoch=obs.episode_epoch,
                step_id=obs.step_id,
                action=ActionSpec(type=ActionType.NOOP),
            )

        finally:
            self.rate_limiter.release()
            latency_ms = int((time.monotonic() - start_time) * 1000)
            self.metrics.record_request(latency_ms, success)

    async def _call_gemini(self, obs: ObsReady) -> ActionSpec:
        """
        Call Gemini API with screenshot.

        Supports both:
        - screenshot_bytes in message (multi-node, loaded by router)
        - Reading from screenshot_path (single-node, local access)
        """
        from vertexai.generative_models import Part

        # Get screenshot bytes (prefer from message, fallback to file)
        screenshot_path = Path(obs.obs_ref.screenshot_path)
        if obs.obs_ref.screenshot_bytes is not None:
            # Use bytes from message (IMPALA/SEED-RL style, multi-node)
            screenshot_bytes = obs.obs_ref.screenshot_bytes
        elif screenshot_path.exists():
            # Fall back to local file read (single-node)
            screenshot_bytes = screenshot_path.read_bytes()
        else:
            raise FileNotFoundError(f"Screenshot not found: {screenshot_path}")

        # Create prompt with image
        client = self._get_client()

        # Determine mime type from path extension
        mime_type = "image/webp"
        if screenshot_path.suffix.lower() == ".png":
            mime_type = "image/png"
        elif screenshot_path.suffix.lower() in (".jpg", ".jpeg"):
            mime_type = "image/jpeg"

        image_part = Part.from_data(screenshot_bytes, mime_type=mime_type)

        prompt = self._build_prompt(obs)

        # Call model
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.generate_content([image_part, prompt]),
        )

        # Parse response to action
        return self._parse_response(response.text)

    def _build_prompt(self, obs: ObsReady) -> str:
        """Build prompt for Gemini."""
        return f"""You are a web automation agent. Given this screenshot of a webpage at {obs.obs_ref.url},
determine the next action to take.

Respond with a JSON object containing the action type and parameters:
- {{"type": "click", "x": <int>, "y": <int>}} - Click at coordinates
- {{"type": "type", "text": "<string>"}} - Type text
- {{"type": "scroll", "direction": "up|down|left|right", "amount": <int>}} - Scroll
- {{"type": "navigate", "url": "<string>"}} - Navigate to URL
- {{"type": "finish"}} - Task is complete
- {{"type": "noop"}} - No action needed

Only output the JSON, no explanation."""

    def _parse_response(self, text: str) -> ActionSpec:
        """Parse Gemini response to ActionSpec."""
        import json
        import re

        # Extract JSON from response
        try:
            # Try to find JSON in response
            json_match = re.search(r'\{[^}]+\}', text)
            if json_match:
                data = json.loads(json_match.group())
            else:
                data = json.loads(text)

            return ActionSpec.from_dict(data)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Failed to parse Gemini response: {e}")
            return ActionSpec(type=ActionType.NOOP)

    def get_metrics(self) -> BackendMetrics:
        """Get backend metrics."""
        return self.metrics


class RateLimitError(Exception):
    """Raised when rate limited by backend."""

    pass


class LocalVLMBackend(PolicyBackend):
    """
    Local VLM backend via vLLM server.

    Sends requests to local vLLM OpenAI-compatible endpoint.
    """

    def __init__(
        self,
        vllm_url: str,
        config: FlowConfig,
        model: str = "llava-v1.5-7b",
        timeout_s: float = 60.0,
    ):
        """
        Initialize local VLM backend.

        Args:
            vllm_url: vLLM server URL (e.g., "http://localhost:8000")
            config: FlowConfig with rate limits
            model: Model name for vLLM
            timeout_s: Request timeout
        """
        self.vllm_url = vllm_url
        self.config = config
        self.model = model
        self.timeout_s = timeout_s

        # Store config for lazy semaphore creation (Issue 2F fix: avoid pickling issues)
        self._max_concurrent = config.local_vlm_max_concurrent
        self._semaphore: Optional[asyncio.Semaphore] = None
        self.metrics = BackendMetrics()

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Get or create semaphore (lazy initialization for pickling)."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        return self._semaphore

    async def infer(self, observations: List[ObsReady]) -> List[ActionReady]:
        """Infer actions using local VLM."""
        tasks = [self._infer_single(obs) for obs in observations]
        return await asyncio.gather(*tasks)

    async def _infer_single(self, obs: ObsReady) -> ActionReady:
        """Infer action for single observation."""
        start_time = time.monotonic()
        success = False

        try:
            async with self._get_semaphore():
                action = await self._call_vllm(obs)
                success = True
                return ActionReady(
                    env_id=obs.env_id,
                    episode_epoch=obs.episode_epoch,
                    step_id=obs.step_id,
                    action=action,
                )
        except Exception as e:
            logger.error(f"VLM inference failed: {e}")
            return ActionReady(
                env_id=obs.env_id,
                episode_epoch=obs.episode_epoch,
                step_id=obs.step_id,
                action=ActionSpec(type=ActionType.NOOP),
            )
        finally:
            latency_ms = int((time.monotonic() - start_time) * 1000)
            self.metrics.record_request(latency_ms, success)

    async def _call_vllm(self, obs: ObsReady) -> ActionSpec:
        """Call vLLM server with screenshot.

        Supports both:
        - screenshot_bytes in message (multi-node, loaded by router)
        - Reading from screenshot_path (single-node, local access)
        """
        import aiohttp

        # Get screenshot bytes (prefer from message, fallback to file)
        screenshot_path = Path(obs.obs_ref.screenshot_path)
        if obs.obs_ref.screenshot_bytes is not None:
            # Use bytes from message (IMPALA/SEED-RL style, multi-node)
            screenshot_bytes = obs.obs_ref.screenshot_bytes
        elif screenshot_path.exists():
            # Fall back to local file read (single-node)
            screenshot_bytes = screenshot_path.read_bytes()
        else:
            raise FileNotFoundError(f"Screenshot not found: {screenshot_path}")

        screenshot_b64 = base64.b64encode(screenshot_bytes).decode()

        # Build request for OpenAI-compatible endpoint
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/webp;base64,{screenshot_b64}"
                        },
                    },
                    {
                        "type": "text",
                        "text": self._build_prompt(obs),
                    },
                ],
            }
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 256,
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.vllm_url}/v1/chat/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.timeout_s),
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"vLLM request failed: {resp.status}")

                data = await resp.json()
                text = data["choices"][0]["message"]["content"]
                return self._parse_response(text)

    def _build_prompt(self, obs: ObsReady) -> str:
        """Build prompt for VLM."""
        return f"""You are a web automation agent viewing a webpage at {obs.obs_ref.url}.
Determine the next action.

Output JSON:
- {{"type": "click", "x": <int>, "y": <int>}}
- {{"type": "type", "text": "<string>"}}
- {{"type": "scroll", "direction": "up|down", "amount": <int>}}
- {{"type": "finish"}}
- {{"type": "noop"}}

JSON only:"""

    def _parse_response(self, text: str) -> ActionSpec:
        """Parse VLM response to ActionSpec."""
        import json
        import re

        try:
            json_match = re.search(r'\{[^}]+\}', text)
            if json_match:
                data = json.loads(json_match.group())
            else:
                data = json.loads(text)

            return ActionSpec.from_dict(data)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Failed to parse VLM response: {e}")
            return ActionSpec(type=ActionType.NOOP)

    def get_metrics(self) -> BackendMetrics:
        """Get backend metrics."""
        return self.metrics


import ray


@ray.remote(num_cpus=0.5)
class PolicyBackendActor:
    """
    Ray actor wrapper for PolicyBackend.

    Makes policy backends visible on the Ray dashboard for monitoring.
    Delegates all inference calls to the underlying backend.

    Ray Configuration:
    - num_cpus=0.5: Light CPU usage (most work is async I/O)
    - Should be colocated with InferenceRouter via placement group
    """

    def __init__(self, config: RolloutConfig, node_id: str = ""):
        """
        Initialize PolicyBackendActor.

        Args:
            config: RolloutConfig with backend selection
            node_id: Node ID for placement (used for LocalVLM)
        """
        self.config = config
        self.node_id = node_id
        self._backend: Optional[PolicyBackend] = None

    def _get_backend(self) -> PolicyBackend:
        """Lazy-initialize the underlying backend."""
        if self._backend is None:
            if self.config.backend == "gemini":
                self._backend = GeminiBackend(self.config.flow_config)
            elif self.config.backend == "local_vlm":
                self._backend = LocalVLMBackend(
                    vllm_url=self.config.vllm_url,
                    config=self.config.flow_config,
                )
            else:
                raise ValueError(f"Unknown backend: {self.config.backend}")
        return self._backend

    async def infer(self, observations: List[ObsReady]) -> List[ActionReady]:
        """
        Infer actions for observations.

        Delegates to the underlying backend.

        Args:
            observations: List of ObsReady with screenshot paths

        Returns:
            List of ActionReady with actions for each observation
        """
        return await self._get_backend().infer(observations)

    def get_metrics(self) -> Dict[str, Any]:
        """Get backend metrics as dict (for Ray serialization)."""
        backend = self._get_backend()
        metrics = backend.get_metrics()
        return {
            "total_requests": metrics.total_requests,
            "successful_requests": metrics.successful_requests,
            "failed_requests": metrics.failed_requests,
            "timeouts": metrics.timeouts,
            "rate_limit_waits": metrics.rate_limit_waits,
            "p50_latency_ms": metrics.get_p50_latency(),
            "p95_latency_ms": metrics.get_p95_latency(),
            "backend_type": self.config.backend,
            "node_id": self.node_id,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Get stats for dashboard display."""
        return self.get_metrics()


def create_backend(config: RolloutConfig, node_id: str = "") -> PolicyBackend:
    """
    Create policy backend from configuration.

    NOTE: This returns a plain Python object (not a Ray actor).
    For Ray dashboard visibility, use create_backend_actor() instead.

    Args:
        config: RolloutConfig with backend selection
        node_id: Node ID for placement (used for LocalVLM)

    Returns:
        Configured PolicyBackend instance
    """
    if config.backend == "gemini":
        return GeminiBackend(config.flow_config)
    elif config.backend == "local_vlm":
        return LocalVLMBackend(
            vllm_url=config.vllm_url,
            config=config.flow_config,
        )
    else:
        raise ValueError(f"Unknown backend: {config.backend}")
