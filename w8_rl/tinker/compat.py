"""
Tinker API compatibility wrapper.

Provides fallback implementations for Tinker APIs that may not be available
or have different signatures across versions.
"""

import logging
import os
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


class TinkerNotAvailableError(ImportError):
    """Raised when Tinker is not installed."""

    pass


class TinkerSamplingAdapter:
    """
    Adapter to provide a Tinker-compatible sample() signature.
    """

    def __init__(self, sampling_client: Any):
        self._client = sampling_client

    def sample(
        self,
        prompts: List[Any],
        max_tokens: int = 2048,
        stop_sequences: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[dict]:
        """
        Synchronous sampling wrapper returning token lists.

        Uses batched submission: all requests are submitted first (non-blocking),
        then all results are collected. This avoids missing Tinker's ~10-second
        clock cycles when the API queue is busy.

        Without batching, sequential submission causes 4+ hour training runs due to
        cumulative queue wait times (avg 6 min/retry × 315 retries observed).
        """
        import tinker

        params = tinker.SamplingParams(max_tokens=max_tokens, stop=stop_sequences)

        # Phase 1: Submit ALL requests first (non-blocking)
        # This ensures all requests enter the queue before any blocking waits
        futures = []
        for prompt in prompts:
            future = self._client.sample(
                prompt=prompt,
                num_samples=1,
                sampling_params=params,
            )
            futures.append(future)

        logger.debug(f"Submitted {len(futures)} sample requests to Tinker queue")

        # Phase 2: Collect all results (blocking)
        # Total wait time is now max(individual_waits) instead of sum(individual_waits)
        results: List[dict] = []
        for i, future in enumerate(futures):
            response = future.result()
            seq = response.sequences[0]
            results.append({
                "tokens": seq.tokens,
                "logprobs": seq.logprobs,
            })
            logger.debug(f"Collected sample result {i + 1}/{len(futures)}")

        return results

    async def sample_async(
        self,
        prompts: List[Any],
        max_tokens: int = 2048,
        stop_sequences: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[dict]:
        """
        Async wrapper to avoid calling sync methods in async context.
        """
        import asyncio

        return await asyncio.to_thread(
            self.sample,
            prompts,
            max_tokens=max_tokens,
            stop_sequences=stop_sequences,
            **kwargs,
        )


def get_tinker_client(
    model_name: str,
    api_key: Optional[str] = None,
) -> Any:
    """
    Get Tinker ServiceClient.

    Args:
        api_key: Tinker API key (uses TINKER_API_KEY env var if not provided)

    Returns:
        tinker.ServiceClient instance

    Raises:
        TinkerNotAvailableError: If tinker is not installed
        ValueError: If API key is not provided
    """
    try:
        import tinker
    except ImportError as e:
        raise TinkerNotAvailableError(
            "tinker package not installed. Install with: pip install tinker"
        ) from e

    key = api_key or os.environ.get("TINKER_API_KEY")
    if not key:
        raise ValueError(
            "Tinker API key required. Set TINKER_API_KEY environment variable "
            "or pass api_key argument."
        )

    service = tinker.ServiceClient(api_key=key)

    # Prefer sampling client if available (Tinker cookbook pattern)
    try:
        # Trained LoRA model ids (e.g., "<uuid>:train:0") should be passed as
        # model_path rather than base_model. Passing them as base_model can
        # cause opaque runtime errors inside the SDK.
        if ":train:" in model_name:
            logger.info("Creating sampling client with model_path (trained model id)")
            model_path = (
                model_name
                if model_name.startswith("tinker://")
                else f"tinker://{model_name}"
            )
            sampling_client = service.create_sampling_client(model_path=model_path)
        else:
            sampling_client = service.create_sampling_client(base_model=model_name)
        return TinkerSamplingAdapter(sampling_client)
    except AttributeError:
        logger.warning(
            "tinker.ServiceClient has no create_sampling_client; "
            "falling back to ServiceClient directly"
        )
        return service


def load_tokenizer(model_name: str) -> Any:
    """
    Load tokenizer for a model.

    Tries tinker.load_tokenizer first, falls back to transformers.

    Args:
        model_name: Model name (e.g., "Qwen/Qwen2.5-7B-Instruct")

    Returns:
        Tokenizer instance

    Raises:
        TinkerNotAvailableError: If neither tinker nor transformers is available
    """
    # Try tinker first
    try:
        import tinker

        return tinker.load_tokenizer(model_name)
    except ImportError:
        pass
    except AttributeError:
        # tinker might not have load_tokenizer
        pass

    # Guard: HF transfer flag requires hf_transfer package.
    hf_transfer_enabled = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER")
    if hf_transfer_enabled and hf_transfer_enabled.strip().lower() in ("1", "true", "yes", "on"):
        try:
            import hf_transfer  # noqa: F401
        except Exception as e:
            raise RuntimeError(
                "HF_HUB_ENABLE_HF_TRANSFER is set but 'hf_transfer' is not installed. "
                "Install it or unset HF_HUB_ENABLE_HF_TRANSFER."
            ) from e

    # Fall back to transformers
    try:
        from transformers import AutoTokenizer

        logger.info(f"Loading tokenizer from transformers: {model_name}")
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except ImportError as e:
        raise TinkerNotAvailableError(
            "Neither tinker nor transformers is available for tokenizer loading. "
            "Install with: pip install tinker or pip install transformers"
        ) from e


def create_model_input(tokens: List[int]) -> Any:
    """
    Create a ModelInput from tokens.

    Args:
        tokens: Token IDs

    Returns:
        tinker.ModelInput or dict fallback
    """
    try:
        import tinker

        return tinker.ModelInput(chunks=[tinker.EncodedTextChunk(tokens=tokens)])
    except (ImportError, AttributeError):
        # Return dict fallback
        return {"tokens": tokens}


class StubPolicy:
    """
    Stub policy for testing without Tinker API.

    Returns random tokens for each sample() call.
    Generates task-appropriate content (HTML for Design2Code, git diff for SWE-bench).
    """

    # Mock git diff for SWE-bench testing
    MOCK_GIT_DIFF = '''diff --git a/test.py b/test.py
--- a/test.py
+++ b/test.py
@@ -1,3 +1,4 @@
 def hello():
-    return "world"
+    # Fixed the bug
+    return "world!"
'''

    def __init__(
        self,
        tokenizer: Any,
        default_response: str = "up",
    ):
        """
        Initialize stub policy.

        Args:
            tokenizer: Tokenizer for encoding default response
            default_response: Default action to return (e.g. "up" for Griddly)
        """
        self._tokenizer = tokenizer
        self._default_response = default_response
        self._call_count = 0

    def sample(
        self,
        prompts: List[Any],
        **kwargs: Any,
    ) -> List[dict]:
        """
        Generate stub responses.

        Detects task type from prompt and generates appropriate content:
        - Design2Code: HTML content
        - SWE-bench: Git diff patch

        Args:
            prompts: List of model inputs
            **kwargs: Ignored

        Returns:
            List of response dicts with tokens and logprobs
        """
        import json
        import random

        self._call_count += 1
        results = []

        # Superset of common Griddly actions (Grid + Tank controls)
        # The environment handles mapping or ignoring invalid keys for the specific game.
        common_griddly_actions = ["w", "a", "s", "d", "1", "2", "3"]

        for prompt in prompts:
            # Detect task type from prompt content
            # Handle various prompt formats: dict, ModelInput, etc.
            prompt_text = self._extract_prompt_text(prompt)
            task_type = self._detect_task_type(prompt_text)

            # Generate appropriate content based on task type
            if task_type == "swebench":
                content = self.MOCK_GIT_DIFF
                action_json = json.dumps({
                    "type": "submit",
                    "content": content,
                })
                response_text = f"<action>{action_json}</action>"
                logger.debug("StubPolicy: Detected SWE-bench task, generating mock git diff")
            elif task_type == "griddly":
                # Generate random valid Griddly action
                action = random.choice(common_griddly_actions)
                response_text = f"<action>{action}</action>"
                logger.debug(f"StubPolicy: Detected Griddly task, generating action: {action}")
            else:
                # Design2Code or unknown - use default
                action_json = json.dumps({
                    "type": "submit",
                    "content": self._default_response,
                })
                response_text = f"<action>{action_json}</action>"
                logger.debug("StubPolicy: Using default Design2Code response")

            # Tokenize if possible
            if self._tokenizer is not None:
                tokens = self._tokenizer.encode(response_text)
            else:
                # Mock tokens
                tokens = list(range(100, 200))

            # Generate mock logprobs (all low probability for stub)
            logprobs = [-2.0 - random.random() for _ in tokens]

            results.append({
                "tokens": tokens,
                "logprobs": logprobs,
                "text": response_text,
            })

        logger.debug(
            f"StubPolicy.sample() call #{self._call_count}, {len(prompts)} prompts"
        )
        return results

    def _extract_prompt_text(self, prompt: Any) -> str:
        """
        Extract text content from various prompt formats.

        Handles:
        - dict with 'messages' key (from W8RLRenderer)
        - dict with 'tokens' key (tokenized prompt)
        - tinker.ModelInput objects
        - String prompts
        """
        if prompt is None:
            return ""

        # Dict format from W8RLRenderer
        if isinstance(prompt, dict):
            # Check for messages list
            messages = prompt.get("messages", [])
            if messages:
                parts = []
                for msg in messages:
                    content = msg.get("content", "")
                    if content:
                        parts.append(str(content))
                return " ".join(parts)

            # Check for raw tokens that we can decode
            tokens = prompt.get("tokens")
            if tokens and self._tokenizer:
                try:
                    return self._tokenizer.decode(tokens, skip_special_tokens=True)
                except Exception:
                    pass

        # Try accessing as tinker.ModelInput
        if hasattr(prompt, "chunks"):
            try:
                for chunk in prompt.chunks:
                    if hasattr(chunk, "tokens") and self._tokenizer:
                        return self._tokenizer.decode(chunk.tokens, skip_special_tokens=True)
            except Exception:
                pass

        # Fallback: stringify
        return str(prompt)

    def _detect_task_type(self, prompt_text: str) -> str:
        """
        Detect task type from prompt content.

        Returns:
            "griddly", "swebench", or "design2code"
        """
        text_lower = prompt_text.lower()

        # Griddly indicators (check first - most specific)
        griddly_indicators = [
            "grid-based game",
            "griddly",
            "current grid map",
            "grid map:",
            "your position:",
            "goal position:",
            "navigate",
            "maze",
        ]

        # SWE-bench indicators
        swebench_indicators = [
            "fix the bug",
            "patch",
            "git diff",
            "traceback",
            "exception",
            "error:",
            "django",
            "astropy",
            "sympy",
            "scikit",
            "pytest",
            "unittest",
            "/testbed",
            "fail_to_pass",
        ]

        # Design2Code indicators
        design2code_indicators = [
            "reference image",
            "html/css",
            "visual",
            "generate html",
            "webpage",
            "design2code",
        ]

        # Check Griddly first (most specific)
        for indicator in griddly_indicators:
            if indicator in text_lower:
                return "griddly"

        # Check Design2Code (has priority over SWE-bench due to specificity)
        for indicator in design2code_indicators:
            if indicator in text_lower:
                return "design2code"

        # Check SWE-bench
        for indicator in swebench_indicators:
            if indicator in text_lower:
                return "swebench"

        # Default to design2code
        return "design2code"

    def _detect_swebench_task(self, prompt_text: str) -> bool:
        """
        Detect if the prompt is for a SWE-bench task (deprecated, use _detect_task_type).

        SWE-bench indicators:
        - No reference image mentioned
        - Bug/fix related keywords
        - Repository paths
        """
        return self._detect_task_type(prompt_text) == "swebench"


class MockTinkerClient:
    """
    Mock Tinker client for testing without API.

    Provides stub implementations of sample(), forward_backward(), optim_step().
    """

    def __init__(self, model_name: str = "stub"):
        """
        Initialize mock client.

        Args:
            model_name: Model name (stored but not used)
        """
        self.model_name = model_name
        self._sample_calls = 0
        self._forward_backward_calls = 0
        self._optim_step_calls = 0

    def sample(
        self,
        prompts: List[Any],
        max_tokens: int = 2048,
        stop_sequences: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[dict]:
        """
        Mock sample - returns stub responses.

        Args:
            prompts: List of model inputs
            max_tokens: Max tokens to generate
            stop_sequences: Stop sequences
            **kwargs: Ignored

        Returns:
            List of response dicts
        """
        import json
        import random

        self._sample_calls += 1
        results = []

        for i, _ in enumerate(prompts):
            # Generate stub HTML
            html = f"<html><body><h1>Mock Response {i}</h1></body></html>"
            action_json = json.dumps({"type": "submit", "content": html})
            response_text = f"<action>{action_json}</action>"

            # Mock tokens (just indices)
            tokens = list(range(100 + i * 10, 200 + i * 10))
            logprobs = [-1.5 - random.random() * 0.5 for _ in tokens]

            results.append({
                "tokens": tokens,
                "logprobs": logprobs,
                "text": response_text,
            })

        logger.debug(f"MockTinkerClient.sample() call #{self._sample_calls}")
        return results

    def forward_backward(
        self,
        trajectories: List[Any],
        **kwargs: Any,
    ) -> dict:
        """
        Mock forward_backward - returns stub gradients.

        Args:
            trajectories: List of trajectories
            **kwargs: Ignored

        Returns:
            Dict with loss and gradient info
        """
        import random

        self._forward_backward_calls += 1
        logger.debug(
            f"MockTinkerClient.forward_backward() call #{self._forward_backward_calls}"
        )

        # trajectories is actually a list of TrainingDatum objects
        datums = trajectories
        return {
            "loss": random.uniform(0.5, 2.0),
            "grad_norm": random.uniform(0.1, 1.0),
            "num_tokens": sum(len(d.tokens) for d in datums),
        }

    def optim_step(self, **kwargs: Any) -> dict:
        """
        Mock optim_step - no-op.

        Args:
            **kwargs: Ignored

        Returns:
            Dict with step info
        """
        self._optim_step_calls += 1
        logger.debug(f"MockTinkerClient.optim_step() call #{self._optim_step_calls}")

        return {
            "step": self._optim_step_calls,
            "lr": 1e-4,
        }

    async def forward_backward_async(
        self,
        datums: List[Any],
        **kwargs: Any,
    ) -> dict:
        """
        Async mock forward_backward - returns stub gradients.

        Args:
            datums: List of training datums
            **kwargs: Ignored

        Returns:
            Dict with loss and gradient info
        """
        return self.forward_backward(datums, **kwargs)

    async def optim_step_async(self, params: Any = None, **kwargs: Any) -> dict:
        """
        Async mock optim_step - no-op.

        Args:
            params: Adam parameters (ignored)
            **kwargs: Ignored

        Returns:
            Dict with step info
        """
        return self.optim_step(**kwargs)

    def get_stats(self) -> dict:
        """
        Get client statistics.

        Returns:
            Dict with call counts
        """
        return {
            "sample_calls": self._sample_calls,
            "forward_backward_calls": self._forward_backward_calls,
            "optim_step_calls": self._optim_step_calls,
        }
