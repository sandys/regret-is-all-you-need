"""
ObsRef adapter for OpenEnv interface.

Converts internal ObsRef to W8RLObservation for HTTP/WebSocket responses.

Per CODEX-RAY-SERVE.md:
- ObsRef is the canonical internal observation type
- Adapters convert to interface-specific formats
- Must preserve ObsRef fields in metadata
"""

import base64
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from w8_rl.openenv.models import W8RLObservation
from w8_rl.rollout.messages import ObsRef

logger = logging.getLogger(__name__)


def obsref_to_observation(
    obs_ref: ObsRef,
    include_screenshot: bool = False,
) -> W8RLObservation:
    """
    Convert ObsRef to W8RLObservation.

    Args:
        obs_ref: Internal observation reference
        include_screenshot: Whether to include screenshot as base64 in metadata

    Returns:
        W8RLObservation for OpenEnv response
    """
    # Build text content from ObsRef fields
    content_parts = []

    # URL information
    if obs_ref.url:
        content_parts.append(f"Current URL: {obs_ref.url}")

    # Signals summary (if any)
    if obs_ref.signals:
        signals_summary = _format_signals(obs_ref.signals)
        if signals_summary:
            content_parts.append(f"Page signals: {signals_summary}")

    # Default content if nothing to show
    if not content_parts:
        content_parts.append("Page loaded successfully.")

    content = "\n".join(content_parts)

    # Build metadata preserving ObsRef fields
    metadata: Dict[str, Any] = {
        "env_id": obs_ref.env_id,
        "episode_epoch": obs_ref.episode_epoch,
        "step_id": obs_ref.step_id,
        "screenshot_path": obs_ref.screenshot_path,
        "url": obs_ref.url,
        "signals": obs_ref.signals,
        "timestamp_ms": obs_ref.timestamp_ms,
    }

    if obs_ref.dom_ref:
        metadata["dom_ref"] = obs_ref.dom_ref

    # Optionally include screenshot as base64
    if include_screenshot:
        screenshot_b64 = _load_screenshot_base64(obs_ref)
        if screenshot_b64:
            metadata["screenshot_base64"] = screenshot_b64

    return W8RLObservation(
        content=content,
        metadata=metadata,
    )


def observation_to_obsref(
    observation: W8RLObservation,
    env_id: int = 0,
    epoch: int = 0,
    step_id: int = 0,
) -> ObsRef:
    """
    Convert W8RLObservation back to ObsRef.

    Used when receiving observations from external sources.

    Args:
        observation: OpenEnv observation
        env_id: Environment ID (if not in metadata)
        epoch: Episode epoch (if not in metadata)
        step_id: Step ID (if not in metadata)

    Returns:
        ObsRef internal representation
    """
    meta = observation.metadata or {}

    return ObsRef(
        env_id=meta.get("env_id", env_id),
        episode_epoch=meta.get("episode_epoch", epoch),
        step_id=meta.get("step_id", step_id),
        screenshot_path=meta.get("screenshot_path", ""),
        url=meta.get("url", ""),
        signals=meta.get("signals", {}),
        timestamp_ms=meta.get("timestamp_ms", 0),
        dom_ref=meta.get("dom_ref"),
    )


def _format_signals(signals: Dict[str, Any]) -> str:
    """Format signals dict into human-readable string."""
    if not signals:
        return ""

    parts = []

    # Layout timing
    if "layout_duration_ms" in signals:
        parts.append(f"layout={signals['layout_duration_ms']}ms")

    # CLS (Cumulative Layout Shift)
    if "cls_score" in signals:
        parts.append(f"CLS={signals['cls_score']:.3f}")

    # Compositor
    if "compositor_frame_rate" in signals:
        parts.append(f"fps={signals['compositor_frame_rate']}")

    # DOM hash (for progress tracking)
    if "dom_hash" in signals:
        parts.append(f"dom={signals['dom_hash'][:8]}")

    return ", ".join(parts) if parts else ""


def _load_screenshot_base64(obs_ref: ObsRef) -> Optional[str]:
    """Load screenshot from path and encode as base64."""
    # Use pre-loaded bytes if available
    if obs_ref.screenshot_bytes:
        return base64.b64encode(obs_ref.screenshot_bytes).decode("utf-8")

    # Load from path
    if not obs_ref.screenshot_path:
        return None

    path = Path(obs_ref.screenshot_path)
    if not path.exists():
        logger.warning(f"Screenshot not found: {path}")
        return None

    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        logger.warning(f"Failed to load screenshot {path}: {e}")
        return None
