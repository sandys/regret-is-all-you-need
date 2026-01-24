"""
Ray utilities for Tinker RL integration.

Provides helpers for awaiting Ray ObjectRefs in async contexts with proper
timeout handling.
"""

import asyncio
import logging
import os
from typing import Any, TypeVar

import ray

logger = logging.getLogger(__name__)

# Default timeout for Ray calls (5 minutes)
DEFAULT_RAY_TIMEOUT_S = float(os.environ.get("W8RL_TINKER_RAY_TIMEOUT_S", "300"))

T = TypeVar("T")


async def await_ray(
    obj_ref: ray.ObjectRef,
    timeout_s: float = DEFAULT_RAY_TIMEOUT_S,
) -> Any:
    """
    Await a Ray ObjectRef in an async context with timeout.

    CRITICAL: Do not use `await actor.method.remote()` directly in async code.
    Use this helper instead to:
    1. Avoid event-loop blocking issues
    2. Enforce consistent timeout policy
    3. Provide proper error handling

    Args:
        obj_ref: Ray ObjectRef to await
        timeout_s: Timeout in seconds (default: 300s / 5 minutes)

    Returns:
        Result from the Ray call

    Raises:
        asyncio.TimeoutError: If the call exceeds timeout_s
        ray.exceptions.RayError: If the Ray call fails

    Example:
        # WRONG: await self._env_actor.reset_external.remote(...)

        # CORRECT:
        result = await await_ray(
            self._env_actor.reset_external.remote(task_payload)
        )
    """
    loop = asyncio.get_event_loop()

    async def _get() -> Any:
        # Run ray.get in a thread pool executor to avoid blocking the event loop
        return await loop.run_in_executor(None, ray.get, obj_ref)

    return await asyncio.wait_for(_get(), timeout=timeout_s)


async def await_ray_batch(
    obj_refs: list[ray.ObjectRef],
    timeout_s: float = DEFAULT_RAY_TIMEOUT_S,
) -> list[Any]:
    """
    Await multiple Ray ObjectRefs concurrently with timeout.

    Args:
        obj_refs: List of Ray ObjectRefs to await
        timeout_s: Timeout in seconds for ALL refs (default: 300s)

    Returns:
        List of results from the Ray calls (in same order as input)

    Raises:
        asyncio.TimeoutError: If any call exceeds timeout_s
        ray.exceptions.RayError: If any Ray call fails
    """
    if not obj_refs:
        return []

    loop = asyncio.get_event_loop()

    async def _get_all() -> list[Any]:
        return await loop.run_in_executor(None, ray.get, obj_refs)

    return await asyncio.wait_for(_get_all(), timeout=timeout_s)


def is_ray_initialized() -> bool:
    """Check if Ray is initialized."""
    return ray.is_initialized()


def init_ray_if_needed(address: str | None = None, **kwargs: Any) -> None:
    """
    Initialize Ray if not already initialized.

    Args:
        address: Ray cluster address (e.g., "ray://ray-head:10001")
        **kwargs: Additional arguments passed to ray.init()
    """
    if not ray.is_initialized():
        init_kwargs = {"ignore_reinit_error": True}
        if address:
            init_kwargs["address"] = address
        init_kwargs.update(kwargs)
        ray.init(**init_kwargs)
        logger.info(f"Ray initialized with address={address}")
