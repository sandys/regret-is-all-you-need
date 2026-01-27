"""
Training utilities for Tinker RL integration.

Provides GRPO-style advantage computation and training data assembly
for Design2Code tasks.
"""

import asyncio
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from w8_rl.tinker.types import (
    Action,
    Logprobs,
    Trajectory,
    Transition,
    TokensWithLogprobs,
)

logger = logging.getLogger(__name__)


@dataclass
class TrainingDatum:
    """
    Single training example for Tinker's forward_backward.

    Contains tokens (prompt + response), logprobs from sampling,
    and advantages for policy gradient.
    """

    # Full token sequence (context + target)
    tokens: List[int]

    # Target tokens (response only)
    target_tokens: List[int]

    # Log probabilities from sampling policy
    target_logprobs: List[float]

    # Advantages: 0 for context tokens, advantage value for target tokens
    target_advantages: List[float]

    # Optional metadata
    task_id: str = ""
    reward: float = 0.0


@dataclass
class TrainingBatch:
    """Batch of training data for forward_backward."""

    datums: List[TrainingDatum]
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class TrajectoryWithAdvantage:
    """Trajectory with computed advantage."""

    trajectory: Trajectory
    advantage: float
    reward: float


def compute_group_advantages(
    trajectory_groups: List[List[Trajectory]],
    normalize: bool = True,
    eps: float = 1e-8,
) -> List[List[float]]:
    """
    Compute per-group mean centering for GRPO.

    In GRPO (Group Relative Policy Optimization), advantages are computed
    relative to other trajectories in the same group (same task, different
    rollouts). This encourages the policy to produce better responses than
    its own alternatives.

    Args:
        trajectory_groups: List of trajectory groups, where each group
            contains multiple trajectories for the same task.
        normalize: Whether to normalize advantages by group std dev.
        eps: Small epsilon for numerical stability.

    Returns:
        List of advantage lists, parallel to trajectory_groups.
    """
    all_advantages = []

    for group in trajectory_groups:
        # Extract total rewards from each trajectory
        rewards = []
        for traj in group:
            total_reward = sum(t.reward for t in traj.transitions)
            rewards.append(total_reward)

        if len(rewards) == 0:
            all_advantages.append([])
            continue

        # Compute group mean
        mean_reward = sum(rewards) / len(rewards)

        # Compute advantages (reward - mean)
        advantages = [r - mean_reward for r in rewards]

        # Optionally normalize by std dev
        if normalize and len(advantages) > 1:
            variance = sum((a - mean_reward) ** 2 for a in advantages) / len(advantages)
            std = (variance + eps) ** 0.5
            advantages = [a / std for a in advantages]

        all_advantages.append(advantages)

        logger.debug(
            f"Group advantages: rewards={rewards}, mean={mean_reward:.4f}, "
            f"advantages={[f'{a:.4f}' for a in advantages]}"
        )

    return all_advantages


def compute_advantages_flat(
    trajectories: List[Trajectory],
    group_size: int,
    normalize: bool = True,
    eps: float = 1e-8,
) -> List[float]:
    """
    Compute GRPO advantages for a flat list of trajectories.

    Assumes trajectories are ordered by group (task), with group_size
    consecutive trajectories belonging to the same group.

    Args:
        trajectories: Flat list of trajectories.
        group_size: Number of trajectories per group (GRPO K).
        normalize: Whether to normalize advantages.
        eps: Small epsilon for numerical stability.

    Returns:
        List of advantages, parallel to trajectories.
    """
    if len(trajectories) % group_size != 0:
        logger.warning(
            f"Trajectory count {len(trajectories)} not divisible by "
            f"group_size {group_size}. Last group may be incomplete."
        )

    # Split into groups
    groups = []
    for i in range(0, len(trajectories), group_size):
        groups.append(trajectories[i : i + group_size])

    # Compute advantages per group
    group_advantages = compute_group_advantages(groups, normalize=normalize, eps=eps)

    # Flatten back
    flat_advantages = []
    for group_advs in group_advantages:
        flat_advantages.extend(group_advs)

    return flat_advantages


def extract_trajectory_tokens(
    trajectory: Trajectory,
) -> Tuple[List[int], List[int], List[float]]:
    """
    Extract tokens and logprobs from a trajectory.

    For Design2Code (single-step tasks), the trajectory has exactly one
    transition containing the prompt observation and the response action.

    Args:
        trajectory: Trajectory to extract from.

    Returns:
        Tuple of (context_tokens, target_tokens, target_logprobs).
    """
    if not trajectory.transitions:
        return [], [], []

    # For single-step tasks, use the first (and only) transition
    transition = trajectory.transitions[0]

    # Extract context tokens from observation
    obs = transition.ob
    if hasattr(obs, "chunks") and obs.chunks:
        # Tinker ModelInput format
        context_tokens = []
        for chunk in obs.chunks:
            if hasattr(chunk, "tokens"):
                context_tokens.extend(chunk.tokens)
    elif isinstance(obs, dict):
        context_tokens = obs.get("tokens", [])
    else:
        context_tokens = []

    # Extract target tokens and logprobs from action
    action = transition.ac
    if isinstance(action, TokensWithLogprobs):
        target_tokens = action.tokens
        target_logprobs = action.logprobs
    elif isinstance(action, dict):
        target_tokens = action.get("tokens", [])
        target_logprobs = action.get("logprobs", [])
    else:
        target_tokens = list(action) if action else []
        target_logprobs = [0.0] * len(target_tokens)

    return context_tokens, target_tokens, target_logprobs


def assemble_training_data(
    trajectories: List[Trajectory],
    advantages: List[float],
    task_ids: Optional[List[str]] = None,
) -> List[TrainingDatum]:
    """
    Convert trajectories to Tinker training format.

    Args:
        trajectories: List of trajectories from rollouts.
        advantages: List of advantages, parallel to trajectories.
        task_ids: Optional list of task IDs for logging.

    Returns:
        List of TrainingDatum objects for forward_backward.
    """
    if len(trajectories) != len(advantages):
        raise ValueError(
            f"trajectories ({len(trajectories)}) and advantages ({len(advantages)}) "
            "must have same length"
        )

    datums = []
    for i, (traj, adv) in enumerate(zip(trajectories, advantages)):
        context_tokens, target_tokens, target_logprobs = extract_trajectory_tokens(traj)

        if not target_tokens:
            logger.warning(f"Trajectory {i} has no target tokens, skipping")
            continue

        # Ensure logprobs match target length
        if len(target_logprobs) != len(target_tokens):
            logger.warning(
                f"Trajectory {i}: logprobs length ({len(target_logprobs)}) != "
                f"target length ({len(target_tokens)}). Padding/truncating."
            )
            if len(target_logprobs) < len(target_tokens):
                target_logprobs = target_logprobs + [0.0] * (
                    len(target_tokens) - len(target_logprobs)
                )
            else:
                target_logprobs = target_logprobs[: len(target_tokens)]

        # Full token sequence
        tokens = context_tokens + target_tokens

        # Advantages: zeros for context, advantage value for each target token
        target_advantages = [0.0] * len(context_tokens) + [adv] * len(target_tokens)

        # Extract reward from trajectory
        reward = sum(t.reward for t in traj.transitions)

        # Task ID
        task_id = task_ids[i] if task_ids and i < len(task_ids) else ""

        datum = TrainingDatum(
            tokens=tokens,
            target_tokens=target_tokens,
            target_logprobs=target_logprobs,
            target_advantages=target_advantages,
            task_id=task_id,
            reward=reward,
        )
        datums.append(datum)

    logger.info(f"Assembled {len(datums)} training datums from {len(trajectories)} trajectories")
    return datums


def compute_training_metrics(
    datums: List[TrainingDatum],
    trajectories: List[Trajectory],
) -> Dict[str, float]:
    """
    Compute training metrics from datums and trajectories.

    Args:
        datums: Training data.
        trajectories: Source trajectories.

    Returns:
        Dict of metric name to value.
    """
    if not datums:
        return {}

    rewards = [d.reward for d in datums]
    advantages = [d.target_advantages[-1] if d.target_advantages else 0.0 for d in datums]
    token_counts = [len(d.target_tokens) for d in datums]

    metrics = {
        "reward/mean": sum(rewards) / len(rewards),
        "reward/min": min(rewards),
        "reward/max": max(rewards),
        "reward/correct": sum(1 for r in rewards if r > 0.5) / len(rewards),
        "advantage/mean": sum(advantages) / len(advantages),
        "advantage/std": (
            sum((a - sum(advantages) / len(advantages)) ** 2 for a in advantages)
            / len(advantages)
        )
        ** 0.5,
        "tokens/mean": sum(token_counts) / len(token_counts),
        "tokens/total": sum(token_counts),
        "batch_size": len(datums),
    }

    return metrics


@dataclass
class AdamParams:
    """Adam optimizer parameters."""

    lr: float = 4e-5
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    # Set grad_clip_norm to enable grad_norm reporting in Tinker SDK
    # Use a very large value (1e12) to effectively disable clipping while still getting metrics
    grad_clip_norm: float = 1e12


class TinkerTrainingClient:
    """
    Wrapper for Tinker's training API.

    Provides forward_backward and optim_step methods that work with
    our TrainingDatum format.
    """

    def __init__(
        self,
        service_client: Any,
        model_name: str,
        lora_rank: int = 32,
        allow_mock: bool = False,
    ):
        """
        Initialize training client.

        Args:
            service_client: Tinker ServiceClient instance.
            model_name: Base model name.
            lora_rank: LoRA rank for parameter-efficient training.
        """
        self._service = service_client
        self._model_name = model_name
        self._lora_rank = lora_rank
        self._allow_mock = allow_mock
        self._training_client = None
        self._step_count = 0
        self._training_model_id: str | None = None

    def _extract_model_id(self, client: Any) -> str | None:
        """Best-effort extraction of the training model id from the SDK client."""
        # Tinker SDK variants may expose different attribute names.
        candidates = (
            "model_id",
            "training_model_id",
            "lora_model_id",
            "id",
            "model",
        )
        for name in candidates:
            value = getattr(client, name, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    async def get_training_model_id_async(self) -> str | None:
        """
        Ensure the training client exists and return its model id if available.

        This is used to persist the trained model id to disk so evaluation
        can run against the actual trained checkpoint.
        """
        client = await self.ensure_training_client_async()
        if self._training_model_id:
            return self._training_model_id
        model_id = self._extract_model_id(client)
        if model_id:
            logger.info(f"Training model id: {model_id}")
        else:
            logger.warning("Training model id not exposed by Tinker SDK client")
        self._training_model_id = model_id
        return model_id

    async def save_weights_for_sampler_async(self, name: str) -> str | None:
        """
        Export training weights into a sampler-compatible model path.

        Tinker's sampling API does not accept raw training model ids. The
        training client must export weights for the sampler, which yields a
        valid `tinker://.../sampler_weights/...` path.
        """
        client = await self.ensure_training_client_async()
        if isinstance(client, MockTrainingClient):
            logger.warning("Mock training client cannot export sampler weights")
            return None

        try:
            if hasattr(client, "save_weights_for_sampler_async"):
                result = client.save_weights_for_sampler_async(name=name)
                if inspect.isawaitable(result):
                    resp = await result
                else:
                    # Older SDKs may return a future-like object with .result().
                    resp = await asyncio.to_thread(result.result)
            elif hasattr(client, "save_weights_for_sampler"):
                result = client.save_weights_for_sampler(name=name)
                if inspect.isawaitable(result):
                    resp = await result
                else:
                    resp = await asyncio.to_thread(result.result)
            else:
                logger.warning("Training client has no save_weights_for_sampler method")
                return None
        except Exception as e:
            logger.error(f"Failed to export sampler weights: {e}")
            return None

        # Some SDK variants return nested future-like wrappers even after await.
        for _ in range(3):
            if inspect.isawaitable(resp):
                resp = await resp
                continue
            if hasattr(resp, "result"):
                resp = await asyncio.to_thread(resp.result)
                continue
            break

        path = getattr(resp, "path", None)
        if isinstance(path, str) and path:
            logger.info(f"Sampler model path: {path}")
            return path
        logger.error(f"Sampler export succeeded but no path was returned: {resp}")
        return None

    def _ensure_training_client(self) -> Any:
        """Ensure training client is created."""
        if self._training_client is None:
            # Avoid calling sync Tinker APIs from an async context. The async
            # caller must use ensure_training_client_async() instead.
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # No running loop; safe to proceed synchronously.
                loop = None
            if loop is not None:
                raise RuntimeError(
                    "Training client not initialized in async context. "
                    "Call ensure_training_client_async() first."
                )
            if self._service is None:
                if self._allow_mock:
                    self._training_client = MockTrainingClient()
                    return self._training_client
                raise RuntimeError(
                    "Tinker training API not available (service_client is None)."
                )
            try:
                import tinker

                self._training_client = self._service.create_lora_training_client(
                    base_model=self._model_name,
                    rank=self._lora_rank,
                )
            except (ImportError, AttributeError) as e:
                if self._allow_mock:
                    logger.warning(f"Could not create training client: {e}")
                    self._training_client = MockTrainingClient()
                else:
                    raise RuntimeError(
                        "Tinker training API not available (create_lora_training_client missing)."
                    ) from e
        return self._training_client

    async def ensure_training_client_async(self) -> Any:
        """
        Ensure the training client is created without blocking the event loop.

        Prefer the async Tinker API when available. If only the synchronous
        API exists, call it in a worker thread to avoid deadlocks.
        """
        if self._training_client is not None:
            return self._training_client

        if self._service is None:
            if self._allow_mock:
                self._training_client = MockTrainingClient()
                return self._training_client
            raise RuntimeError(
                "Tinker training API not available (service_client is None)."
            )

        try:
            import tinker  # noqa: F401

            if hasattr(self._service, "create_lora_training_client_async"):
                self._training_client = await self._service.create_lora_training_client_async(
                    base_model=self._model_name,
                    rank=self._lora_rank,
                )
            elif hasattr(self._service, "create_lora_training_client"):
                # Run sync client creation off the event loop.
                self._training_client = await asyncio.to_thread(
                    self._service.create_lora_training_client,
                    base_model=self._model_name,
                    rank=self._lora_rank,
                )
            else:
                raise AttributeError("No training client creation method found")
        except (ImportError, AttributeError) as e:
            if self._allow_mock:
                logger.warning(f"Could not create training client: {e}")
                self._training_client = MockTrainingClient()
            else:
                raise RuntimeError(
                    "Tinker training API not available "
                    "(create_lora_training_client[_async] missing)."
                ) from e

        return self._training_client

    def forward_backward(
        self,
        datums: List[TrainingDatum],
        loss_fn: str = "importance_sampling",
    ) -> Dict[str, float]:
        """
        Compute forward pass and gradients.

        Args:
            datums: Training data.
            loss_fn: Loss function to use.

        Returns:
            Dict with loss, grad_norm, etc.
        """
        client = self._ensure_training_client()

        # If using mock client, use mock forward_backward
        if isinstance(client, MockTrainingClient):
            return client.forward_backward(datums, loss_fn=loss_fn)

        try:
            import tinker
            import torch
            from tinker.types import TensorData

            # Convert datums to Tinker format per cookbook pattern
            tinker_datums = []
            for d in datums:
                # Build model_input from tokens
                model_input = tinker.ModelInput(
                    chunks=[tinker.EncodedTextChunk(tokens=d.tokens)]
                )

                # Pad logprobs and advantages to match full sequence length
                seq_len = len(d.tokens)
                context_len = seq_len - len(d.target_tokens)

                # target_tokens: zeros for context, actual tokens for target
                target_tokens = [0] * context_len + d.target_tokens

                # logprobs: zeros for context, actual logprobs for target
                padded_logprobs = [0.0] * context_len + d.target_logprobs

                # advantages: zeros for context, advantage value for target
                # Note: d.target_advantages already has the full length with zeros for context
                padded_advantages = d.target_advantages

                tinker_datum = tinker.types.Datum(
                    model_input=model_input,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                        "logprobs": TensorData.from_torch(torch.tensor(padded_logprobs)),
                        "advantages": TensorData.from_torch(torch.tensor(padded_advantages)),
                    },
                )
                tinker_datums.append(tinker_datum)

            # Call forward_backward
            future = client.forward_backward(
                tinker_datums,
                loss_fn=loss_fn,
            )
            result = future.result()

            # ForwardBackwardOutput should contain numerical outputs (losses, logits, etc.)
            # per Tinker docs: ".result() yields the numerical outputs"
            num_tokens = sum(len(d.target_tokens) for d in datums)

            # Try to extract loss from various possible locations in SDK response
            loss = 0.0
            grad_norm = 0.0

            # Log result structure for debugging
            result_attrs = [a for a in dir(result) if not a.startswith('_')]
            logger.info(f"forward_backward result attributes: {result_attrs}")

            # Check various possible attribute names for loss
            for loss_attr in ("loss", "losses", "total_loss", "mean_loss"):
                if hasattr(result, loss_attr):
                    loss_val = getattr(result, loss_attr)
                    if loss_val is not None:
                        try:
                            if hasattr(loss_val, "item"):
                                loss = float(loss_val.item())
                            elif hasattr(loss_val, "mean"):
                                loss = float(loss_val.mean())
                            else:
                                loss = float(loss_val)
                            logger.info(f"forward_backward: extracted loss={loss} from result.{loss_attr}")
                            break
                        except Exception as e:
                            logger.debug(f"forward_backward: failed to extract loss from {loss_attr}: {e}")

            # Check for grad_norm
            for grad_attr in ("grad_norm", "gradient_norm", "total_grad_norm"):
                if hasattr(result, grad_attr):
                    grad_val = getattr(result, grad_attr)
                    if grad_val is not None:
                        try:
                            grad_norm = float(grad_val.item() if hasattr(grad_val, "item") else grad_val)
                            logger.info(f"forward_backward: extracted grad_norm={grad_norm} from result.{grad_attr}")
                            break
                        except Exception as e:
                            logger.debug(f"forward_backward: failed to extract grad_norm from {grad_attr}: {e}")

            # Check metrics dict if present
            if hasattr(result, "metrics") and result.metrics:
                logger.info(f"forward_backward result.metrics: {result.metrics}")
                # Tinker SDK returns loss as 'loss:sum' in metrics
                for loss_key in ("loss", "loss:sum", "loss:mean", "total_loss"):
                    if loss == 0.0 and loss_key in result.metrics:
                        loss = float(result.metrics[loss_key])
                        logger.info(f"forward_backward: extracted loss={loss} from metrics['{loss_key}']")
                        break
                for grad_key in ("grad_norm", "grad_norm:sum", "gradient_norm"):
                    if grad_norm == 0.0 and grad_key in result.metrics:
                        grad_norm = float(result.metrics[grad_key])
                        logger.info(f"forward_backward: extracted grad_norm={grad_norm} from metrics['{grad_key}']")
                        break

            # Check loss_fn_outputs for per-datum losses
            training_logprobs = []
            per_datum_losses = []
            if hasattr(result, "loss_fn_outputs") and result.loss_fn_outputs:
                logger.info(f"forward_backward has {len(result.loss_fn_outputs)} loss_fn_outputs")
                import torch
                for i, output in enumerate(result.loss_fn_outputs):
                    if isinstance(output, dict):
                        logger.debug(f"loss_fn_outputs[{i}] keys: {list(output.keys())}")
                    if "logprobs" in output:
                        training_logprobs.append(output["logprobs"].to_torch())
                    # Try to extract per-datum loss
                    if "loss" in output:
                        try:
                            loss_val = output["loss"]
                            if hasattr(loss_val, "to_torch"):
                                per_datum_losses.append(float(loss_val.to_torch().mean()))
                            elif hasattr(loss_val, "item"):
                                per_datum_losses.append(float(loss_val.item()))
                            else:
                                per_datum_losses.append(float(loss_val))
                        except Exception as e:
                            logger.debug(f"forward_backward: failed to extract loss from output[{i}]: {e}")

                # Compute mean loss from per-datum losses if we didn't find a total loss
                if loss == 0.0 and per_datum_losses:
                    loss = sum(per_datum_losses) / len(per_datum_losses)
                    logger.info(f"forward_backward: computed mean loss={loss} from {len(per_datum_losses)} per-datum losses")

            # Final debug log if still no loss
            if loss == 0.0:
                logger.warning(f"forward_backward: could not extract loss from SDK response")

            return {
                "num_tokens": num_tokens,
                "num_datums": len(datums),
                "has_logprobs": len(training_logprobs) > 0,
                "loss": loss,
                "grad_norm": grad_norm,
            }
        except (ImportError, AttributeError, Exception) as e:
            if self._allow_mock and isinstance(client, MockTrainingClient):
                logger.warning(f"forward_backward fallback to mock: {e}")
                return client.forward_backward(datums, loss_fn=loss_fn)
            raise

    async def forward_backward_async(
        self,
        datums: List[TrainingDatum],
        loss_fn: str = "importance_sampling",
    ) -> Dict[str, float]:
        """Async version of forward_backward."""
        import asyncio

        return await asyncio.to_thread(self.forward_backward, datums, loss_fn)

    def optim_step(self, params: AdamParams) -> Dict[str, Any]:
        """
        Perform optimizer step.

        Args:
            params: Adam optimizer parameters.

        Returns:
            Dict with step info.
        """
        client = self._ensure_training_client()
        self._step_count += 1

        # If using mock client, use mock optim_step
        if isinstance(client, MockTrainingClient):
            return client.optim_step(params)

        try:
            import tinker

            # Use tinker.types.AdamParams per cookbook pattern
            # Pass grad_clip_norm to enable grad_norm reporting (even with large value)
            tinker_params = tinker.types.AdamParams(
                learning_rate=params.lr,
                beta1=params.beta1,
                beta2=params.beta2,
                eps=params.eps,
                grad_clip_norm=params.grad_clip_norm,
            )

            future = client.optim_step(tinker_params)
            result = future.result()

            # OptimStepResponse has optional metrics dict
            step_result = {
                "step": self._step_count,
                "lr": params.lr,
            }

            # Try to extract loss/grad_norm from direct attributes
            if hasattr(result, "loss") and result.loss is not None:
                step_result["loss"] = float(result.loss)
            if hasattr(result, "grad_norm") and result.grad_norm is not None:
                step_result["grad_norm"] = float(result.grad_norm)

            # Extract metrics from optim result if available (per cookbook pattern)
            # Per tinker-cookbook PR #286, OptimStepResponse.metrics contains grad_norm
            if hasattr(result, "metrics") and result.metrics:
                logger.info(f"optim_step result.metrics: {result.metrics}")
                # Merge all metrics, but also check for Tinker-style keys like 'grad_norm:sum'
                step_result.update(result.metrics)
                # Extract grad_norm from various possible key names
                # Tinker SDK returns 'unclipped_grad_l2:mean' when grad_clip_norm is set
                for grad_key in ("grad_norm", "grad_norm:sum", "grad_norm:mean", "gradient_norm",
                                 "unclipped_grad_l2:mean", "unclipped_grad_l2:sum"):
                    if grad_key in result.metrics and step_result.get("grad_norm", 0.0) == 0.0:
                        step_result["grad_norm"] = float(result.metrics[grad_key])
                        logger.info(f"optim_step: extracted grad_norm={step_result['grad_norm']} from metrics['{grad_key}']")
                        break

            # Log for debugging if grad_norm still not found
            if step_result.get("grad_norm", 0.0) == 0.0:
                logger.debug(f"optim_step: grad_norm not found. result attrs: {dir(result)}")

            return step_result
        except (ImportError, AttributeError, Exception) as e:
            if self._allow_mock and isinstance(client, MockTrainingClient):
                logger.warning(f"optim_step fallback to mock: {e}")
                return {
                    "step": self._step_count,
                    "lr": params.lr,
                }
            raise

    async def optim_step_async(self, params: AdamParams) -> Dict[str, Any]:
        """Async version of optim_step."""
        import asyncio

        return await asyncio.to_thread(self.optim_step, params)


class MockTrainingClient:
    """Mock training client for testing without Tinker API."""

    def __init__(self):
        self._fwd_bwd_calls = 0
        self._optim_calls = 0
        # Provide a stable model id for downstream summaries and lints.
        self.model_id = "mock:train:0"

    def forward_backward(
        self,
        datums: List[TrainingDatum],
        loss_fn: str = "importance_sampling",
    ) -> Dict[str, float]:
        """Mock forward_backward."""
        import random

        self._fwd_bwd_calls += 1
        return {
            "loss": random.uniform(0.5, 2.0),
            "grad_norm": random.uniform(0.1, 1.0),
            "num_tokens": sum(len(d.target_tokens) for d in datums),
        }

    def optim_step(self, params: AdamParams) -> Dict[str, Any]:
        """Mock optim_step."""
        self._optim_calls += 1
        return {
            "step": self._optim_calls,
            "lr": params.lr,
        }
