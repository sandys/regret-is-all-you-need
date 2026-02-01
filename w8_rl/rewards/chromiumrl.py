"""
ChromiumRL custom CDP domain rewards.

WootzApp implements a custom ChromiumRL CDP domain with these commands:
- ChromiumRL.enable - Enable tracing with optional capture flags
- ChromiumRL.disable - Disable tracing
- ChromiumRL.getTouchTraces - Touch event traces with element attribution
- ChromiumRL.getLayoutTimings - Per-element layout performance metrics
- ChromiumRL.getCLSAttribution - CLS attribution data
- ChromiumRL.getCompositorLayers - GPU compositor layer information
- ChromiumRL.captureInteraction - Capture signals during an interaction

These provide low-level browser signals for RL reward computation.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ChromiumRLNotAvailableError(Exception):
    """Raised when WootzApp's ChromiumRL domain is not available."""
    pass


# ============================================================================
# Signal Collection
# ============================================================================

async def verify_chromiumrl_available(
    cdp_client,
    session_id: Optional[str] = None,
) -> None:
    """
    Verify ChromiumRL domain is available. Fail fast if not.

    Args:
        cdp_client: CDP client connected to WootzApp

    Raises:
        ChromiumRLNotAvailableError: If ChromiumRL is not available
    """
    try:
        # Try to enable with minimal options to verify domain exists
        await cdp_client.send("ChromiumRL.enable", {}, session_id=session_id)
        await cdp_client.send("ChromiumRL.disable", {}, session_id=session_id)
        logger.info("ChromiumRL domain verified available")
    except Exception as e:
        raise ChromiumRLNotAvailableError(
            f"WootzApp with ChromiumRL domain required. Got: {e}"
        )


async def enable_chromiumrl_tracing(
    cdp_client,
    capture_touch_traces: bool = True,
    capture_layout_timings: bool = True,
    capture_cls_attribution: bool = True,
    capture_compositor_layers: bool = True,
    session_id: Optional[str] = None,
) -> str:
    """
    Enable ChromiumRL tracing.

    Args:
        cdp_client: CDP client connected to WootzApp
        capture_touch_traces: Enable touch trace capture
        capture_layout_timings: Enable layout timing capture
        capture_cls_attribution: Enable CLS attribution capture
        capture_compositor_layers: Enable compositor layer capture

    Returns:
        Session ID for this tracing session
    """
    result = await cdp_client.send(
        "ChromiumRL.enable",
        {
            "captureTouchTraces": capture_touch_traces,
            "captureLayoutTimings": capture_layout_timings,
            "captureCLSAttribution": capture_cls_attribution,
            "captureCompositorLayers": capture_compositor_layers,
        },
        session_id=session_id,
    )
    return result.get("sessionId", "")


async def disable_chromiumrl_tracing(
    cdp_client,
    session_id: Optional[str] = None,
) -> None:
    """Disable ChromiumRL tracing."""
    await cdp_client.send("ChromiumRL.disable", {}, session_id=session_id)


async def collect_touch_traces(
    cdp_client,
    root_node_id: Optional[int] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collect touch event traces with element attribution.

    Args:
        cdp_client: CDP client
        root_node_id: Optional DOM node ID to filter traces
        start_time: Optional start timestamp filter
        end_time: Optional end timestamp filter
        session_id: Optional session ID for tab targeting

    Returns:
        Dict with:
        - traces: List of TouchTrace objects
        - totalEvents: Total event count
        - captureDuration: Duration of capture in ms
    """
    params = {}
    if root_node_id is not None:
        params["rootNodeId"] = root_node_id
    if start_time is not None:
        params["startTime"] = start_time
    if end_time is not None:
        params["endTime"] = end_time

    result = await cdp_client.send("ChromiumRL.getTouchTraces", params, session_id=session_id)
    return {
        "traces": result.get("traces", []),
        "totalEvents": result.get("totalEvents", 0),
        "captureDuration": result.get("captureDuration", 0),
    }


async def collect_layout_timings(
    cdp_client,
    frame_id: str,
    threshold_ms: Optional[float] = None,
    include_zero_time: bool = False,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collect per-element layout performance metrics.

    Args:
        cdp_client: CDP client
        frame_id: Frame ID to get layout timings for
        threshold_ms: Only return elements with layout time > threshold
        include_zero_time: Include elements with zero layout time
        session_id: Optional session ID for tab targeting

    Returns:
        Dict with:
        - elements: List of ElementLayoutTiming objects
        - frameMetrics: FrameLayoutMetrics aggregate metrics
    """
    params = {"frameId": frame_id}
    if threshold_ms is not None:
        params["thresholdMs"] = threshold_ms
    if include_zero_time:
        params["includeZeroTime"] = include_zero_time

    result = await cdp_client.send("ChromiumRL.getLayoutTimings", params, session_id=session_id)
    return {
        "elements": result.get("elements", []),
        "frameMetrics": result.get("frameMetrics", {}),
    }


async def collect_cls_attribution(
    cdp_client,
    min_shift_score: Optional[float] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collect CLS attribution data.

    Args:
        cdp_client: CDP client
        min_shift_score: Only return entries with score > threshold
        session_id: Optional session ID for tab targeting

    Returns:
        Dict with:
        - entries: List of CLSEntry objects
        - totalCLS: Total cumulative layout shift score
        - exceedsGoodThreshold: Whether CLS exceeds 0.1 (good threshold)
    """
    params = {}
    if min_shift_score is not None:
        params["minShiftScore"] = min_shift_score

    result = await cdp_client.send("ChromiumRL.getCLSAttribution", params, session_id=session_id)
    return {
        "entries": result.get("entries", []),
        "totalCLS": result.get("totalCLS", 0.0),
        "exceedsGoodThreshold": result.get("exceedsGoodThreshold", False),
    }


async def collect_compositor_layers(
    cdp_client,
    include_paint_info: bool = True,
    include_transforms: bool = False,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collect GPU compositor layer information.

    Args:
        cdp_client: CDP client
        include_paint_info: Include paint count and rasterization info
        include_transforms: Include layer transform matrices
        session_id: Optional session ID for tab targeting

    Returns:
        Dict with:
        - layers: List of CompositorLayer objects
        - totalGPUMemory: Total GPU memory used in bytes
        - pendingTextureUploads: Number of pending texture uploads
    """
    result = await cdp_client.send(
        "ChromiumRL.getCompositorLayers",
        {
            "includePaintInfo": include_paint_info,
            "includeTransforms": include_transforms,
        },
        session_id=session_id,
    )
    return {
        "layers": result.get("layers", []),
        "totalGPUMemory": result.get("totalGPUMemory", 0),
        "pendingTextureUploads": result.get("pendingTextureUploads", 0),
    }


async def capture_interaction(
    cdp_client,
    interaction_type: str,
    target_node_id: int,
    capture_duration_ms: Optional[int] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Capture all signals during a specific interaction.

    Args:
        cdp_client: CDP client
        interaction_type: Type of interaction (tap, swipe_up, scroll, etc.)
        target_node_id: DOM node ID to interact with
        capture_duration_ms: Duration to capture signals

    Returns:
        Dict with all captured signals:
        - touchTraces: Touch event traces
        - layoutTimings: Layout timing data
        - clsEntries: CLS attribution entries
        - compositorLayers: Compositor layer info
    """
    params = {
        "interactionType": interaction_type,
        "targetNodeId": target_node_id,
    }
    if capture_duration_ms is not None:
        params["captureDurationMs"] = capture_duration_ms

    result = await cdp_client.send(
        "ChromiumRL.captureInteraction",
        params,
        session_id=session_id,
    )
    return {
        "touchTraces": result.get("touchTraces", []),
        "layoutTimings": result.get("layoutTimings", []),
        "clsEntries": result.get("clsEntries", []),
        "compositorLayers": result.get("compositorLayers", []),
    }


async def get_main_frame_id(cdp_client, session_id: Optional[str] = None) -> str:
    """Get the main frame ID for layout timing collection.

    Args:
        cdp_client: CDP client
        session_id: Optional session ID for tab targeting
    """
    result = await cdp_client.send("Page.getFrameTree", {}, session_id=session_id)
    frame_tree = result.get("frameTree", {})
    frame = frame_tree.get("frame", {})
    return frame.get("id", "")


async def start_chromiumrl_capture(
    cdp_client,
    session_id: Optional[str] = None,
) -> None:
    """
    Start ChromiumRL signal capture.

    Must be called after ChromiumRL.enable and before collecting signals.
    This tells ChromiumRL to start recording compositor/layout events.

    NOTE: This command may not be implemented in all WootzApp builds.
    Current builds (as of Jan 2025) do NOT have this command.
    """
    try:
        await cdp_client.send("ChromiumRL.startCapture", {}, session_id=session_id)
        logger.debug("ChromiumRL capture started")
    except Exception as e:
        # Expected to fail on current WootzApp builds
        logger.debug(f"ChromiumRL.startCapture not available: {e}")


async def stop_chromiumrl_capture(
    cdp_client,
    session_id: Optional[str] = None,
) -> None:
    """
    Stop ChromiumRL signal capture.

    Call this before collecting signals to ensure all data is flushed.

    NOTE: This command may not be implemented in all WootzApp builds.
    Current builds (as of Jan 2025) do NOT have this command.
    """
    try:
        await cdp_client.send("ChromiumRL.stopCapture", {}, session_id=session_id)
        logger.debug("ChromiumRL capture stopped")
    except Exception as e:
        # Expected to fail on current WootzApp builds
        logger.debug(f"ChromiumRL.stopCapture not available: {e}")


async def navigate_and_enable_chromiumrl(
    cdp_client,
    url: str,
    wait_time: float = 2.0,
    capture_touch_traces: bool = True,
    capture_layout_timings: bool = True,
    capture_cls_attribution: bool = True,
    capture_compositor_layers: bool = True,
    session_id: Optional[str] = None,
) -> str:
    """
    Navigate to a URL and enable ChromiumRL using the WARMUP pattern.

    Due to Chromium's process isolation, ChromiumRL must be enabled on the
    same renderer process where the hooks will fire. This function uses the
    proven "warmup" pattern:

    1. Navigate to URL (warms up the renderer)
    2. Wait for page load
    3. Enable ChromiumRL (on the warmed-up renderer)
    4. Reload page (same origin = renderer reuse, triggers hooks with Enabled: 1)

    This pattern was verified to capture 11 layout elements and 6 compositor
    layers with 24MB GPU memory on Jan 2025.

    Args:
        cdp_client: CDP client connected to WootzApp
        url: URL to navigate to
        wait_time: Time to wait for page load (seconds)
        capture_*: Flags passed to ChromiumRL.enable

    Returns:
        ChromiumRL session ID from ChromiumRL.enable
    """
    import asyncio

    cdp_session_id = session_id

    # Step 1: Navigate first to WARM UP the renderer
    logger.info(f"Warming up renderer by navigating to {url}")
    await cdp_client.send("Page.navigate", {"url": url}, session_id=cdp_session_id)

    # Step 2: Wait for page load and renderer to stabilize
    logger.debug(f"Waiting {wait_time}s for page load...")
    await asyncio.sleep(wait_time)

    # Step 3: NOW enable ChromiumRL - on the warmed-up renderer
    logger.info("Enabling ChromiumRL on warmed-up renderer")
    chromiumrl_session_id = await enable_chromiumrl_tracing(
        cdp_client,
        capture_touch_traces=capture_touch_traces,
        capture_layout_timings=capture_layout_timings,
        capture_cls_attribution=capture_cls_attribution,
        capture_compositor_layers=capture_compositor_layers,
        session_id=cdp_session_id,
    )
    logger.info(f"ChromiumRL enabled with session ID: {chromiumrl_session_id}")

    # Step 4: Reload page - same origin = renderer reuse, hooks will fire with Enabled: 1
    logger.info("Reloading page to trigger hooks on enabled renderer")
    await cdp_client.send("Page.reload", {}, session_id=cdp_session_id)
    await asyncio.sleep(wait_time)

    return chromiumrl_session_id


class ChromiumRLSignalCollectionError(Exception):
    """Raised when ChromiumRL signal collection fails."""
    pass


async def collect_all_chromiumrl_signals(
    cdp_client,
    frame_id: Optional[str] = None,
    strict: bool = True,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collect all ChromiumRL signals with strict validation.

    Args:
        cdp_client: CDP client
        frame_id: Frame ID for layout timings (auto-detected if not provided)
        strict: If True, raise exception on any signal collection failure
        session_id: Optional session ID for tab targeting (per_worker_tabs mode)

    Returns:
        Dict containing all signal types

    Raises:
        ChromiumRLSignalCollectionError: If any signal collection fails (when strict=True)
    """
    errors = []
    signals = {
        "touch_traces": [],
        "touch_total_events": 0,
        "layout_elements": [],
        "frame_metrics": {},
        "cls_entries": [],
        "total_cls": 0.0,
        "cls_exceeds_threshold": False,
        "compositor_layers": [],
        "total_gpu_memory": 0,
        "pending_texture_uploads": 0,
    }

    # Get frame ID if not provided
    if frame_id is None:
        try:
            frame_id = await get_main_frame_id(cdp_client, session_id=session_id)
            logger.debug(f"[ChromiumRL] Got main frame ID: {frame_id}")
        except Exception as e:
            errors.append(f"Failed to get frame ID: {e}")
            logger.error(f"[ChromiumRL] ERROR getting frame ID: {e}")

    # Collect touch traces
    try:
        touch = await collect_touch_traces(cdp_client, session_id=session_id)
        signals["touch_traces"] = touch["traces"]
        signals["touch_total_events"] = touch["totalEvents"]
        logger.info(f"[ChromiumRL] Touch traces: {len(touch['traces'])} traces, {touch['totalEvents']} events")
    except Exception as e:
        errors.append(f"Touch traces failed: {e}")
        logger.error(f"[ChromiumRL] ERROR collecting touch traces: {e}")

    # Collect layout timings
    try:
        layout = await collect_layout_timings(cdp_client, frame_id, session_id=session_id)
        signals["layout_elements"] = layout["elements"]
        signals["frame_metrics"] = layout["frameMetrics"]
        metrics = layout["frameMetrics"]
        logger.info(
            f"[ChromiumRL] Layout timings: {len(layout['elements'])} elements, "
            f"totalLayoutTime={metrics.get('totalLayoutTimeMs', 'N/A')}ms, "
            f"totalStyleRecalc={metrics.get('totalStyleRecalcTimeMs', 'N/A')}ms, "
            f"totalPaint={metrics.get('totalPaintTimeMs', 'N/A')}ms, "
            f"LCP={metrics.get('largestContentfulPaint', 'N/A')}ms"
        )
        # Warn if no layout elements (but don't fail - some pages are simple)
        if not layout["elements"]:
            logger.warning("[ChromiumRL] WARNING: No layout elements returned - page may be too simple or ChromiumRL not capturing")
    except Exception as e:
        errors.append(f"Layout timings failed: {e}")
        logger.error(f"[ChromiumRL] ERROR collecting layout timings: {e}")

    # Collect CLS attribution
    try:
        cls = await collect_cls_attribution(cdp_client, session_id=session_id)
        signals["cls_entries"] = cls["entries"]
        signals["total_cls"] = cls["totalCLS"]
        signals["cls_exceeds_threshold"] = cls["exceedsGoodThreshold"]
        logger.info(
            f"[ChromiumRL] CLS attribution: totalCLS={cls['totalCLS']:.4f}, "
            f"{len(cls['entries'])} entries, exceedsThreshold={cls['exceedsGoodThreshold']}"
        )
    except Exception as e:
        errors.append(f"CLS attribution failed: {e}")
        logger.error(f"[ChromiumRL] ERROR collecting CLS attribution: {e}")

    # Collect compositor layers - THIS IS THE ONE USER IS ASKING ABOUT
    try:
        compositor = await collect_compositor_layers(cdp_client, session_id=session_id)
        signals["compositor_layers"] = compositor["layers"]
        signals["total_gpu_memory"] = compositor["totalGPUMemory"]
        signals["pending_texture_uploads"] = compositor["pendingTextureUploads"]
        gpu_kb = compositor["totalGPUMemory"] / 1024
        logger.info(
            f"[ChromiumRL] Compositor layers: {len(compositor['layers'])} layers, "
            f"GPU={gpu_kb:.1f}KB, pendingUploads={compositor['pendingTextureUploads']}"
        )
        # Log individual layer details at debug level
        for i, layer in enumerate(compositor["layers"][:5]):  # First 5 layers
            logger.debug(
                f"[ChromiumRL]   Layer {i}: id={layer.get('layerId')}, "
                f"size={layer.get('width', 0)}x{layer.get('height', 0)}, "
                f"reasons={layer.get('compositingReasons', [])}, "
                f"gpuMem={layer.get('gpuMemoryBytes', 0) / 1024:.1f}KB"
            )
        # Warn if no compositor layers (this is suspicious)
        if not compositor["layers"]:
            logger.warning("[ChromiumRL] WARNING: No compositor layers returned - ChromiumRL.getCompositorLayers may not be working!")
    except Exception as e:
        errors.append(f"Compositor layers failed: {e}")
        logger.error(f"[ChromiumRL] ERROR collecting compositor layers: {e}")

    # Summary log
    logger.info(
        f"[ChromiumRL] Signal collection complete: "
        f"touch={len(signals['touch_traces'])}, "
        f"layout={len(signals['layout_elements'])}, "
        f"cls={len(signals['cls_entries'])}, "
        f"compositor={len(signals['compositor_layers'])}, "
        f"gpu={signals['total_gpu_memory'] / 1024:.1f}KB"
    )

    # If strict mode and any errors, raise exception
    if strict and errors:
        error_msg = f"ChromiumRL signal collection failed with {len(errors)} errors:\n" + "\n".join(f"  - {e}" for e in errors)
        logger.error(error_msg)
        raise ChromiumRLSignalCollectionError(error_msg)

    return signals


# ============================================================================
# Reward Computation
# ============================================================================

@dataclass
class ChromiumRLReward:
    """ChromiumRL reward breakdown with granular signals."""
    # Original signals (for backwards compatibility)
    layout_timing: float = 0.0       # Layout performance improvement
    cls_attribution: float = 1.0     # CLS improvement
    compositor: float = 1.0          # GPU efficiency improvement
    touch_fidelity: float = 1.0      # Touch event handling
    total: float = 0.0               # Weighted combination

    # NEW: Granular signals for more variance (added 2026-01-09)
    paint_time: float = 1.0          # Paint time efficiency (0-1, lower paint time = higher score)
    style_recalc: float = 1.0        # Style recalc efficiency (0-1, lower recalc = higher score)
    layer_count: float = 1.0         # Layer count efficiency (0-1, fewer layers = higher score)
    gpu_memory: float = 1.0          # GPU memory efficiency (0-1, lower memory = higher score)
    dom_depth: float = 1.0           # DOM depth efficiency (0-1, shallower = higher score)
    lcp: float = 1.0                 # Largest Contentful Paint (0-1, faster = higher score)

    # Frame metrics for debugging
    frame_metrics_before: Dict[str, Any] = field(default_factory=dict)
    frame_metrics_after: Dict[str, Any] = field(default_factory=dict)

    # Raw values
    total_cls_before: float = 0.0
    total_cls_after: float = 0.0
    gpu_memory_before: int = 0
    gpu_memory_after: int = 0

    # NEW: Raw metric values for analysis
    raw_paint_time_ms: float = 0.0
    raw_style_recalc_ms: float = 0.0
    raw_layer_count: int = 0
    raw_gpu_memory_kb: float = 0.0
    raw_lcp_ms: float = 0.0


def compute_layout_timing_reward(
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> float:
    """
    Compute reward based on layout timing improvements.

    Uses frameMetrics aggregate data for comparison.
    """
    before_metrics = before.get("frame_metrics", {})
    after_metrics = after.get("frame_metrics", {})

    # Compare total layout time
    before_layout = before_metrics.get("totalLayoutTimeMs", 0)
    after_layout = after_metrics.get("totalLayoutTimeMs", 0)

    # Also consider style recalc and paint time
    before_total = (
        before_layout +
        before_metrics.get("totalStyleRecalcTimeMs", 0) +
        before_metrics.get("totalPaintTimeMs", 0)
    )
    after_total = (
        after_layout +
        after_metrics.get("totalStyleRecalcTimeMs", 0) +
        after_metrics.get("totalPaintTimeMs", 0)
    )

    if before_total == 0:
        return 0.0

    # Improvement ratio: positive if rendering is faster
    improvement = (before_total - after_total) / before_total
    return max(-1.0, min(1.0, improvement))


def compute_cls_attribution_reward(
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> float:
    """
    Compute reward based on CLS reduction.

    Uses totalCLS from getCLSAttribution.
    """
    before_cls = before.get("total_cls", 0.0)
    after_cls = after.get("total_cls", 0.0)

    if before_cls == 0:
        # No CLS before - penalize if we introduced shifts
        return 0.0 if after_cls == 0 else -0.5

    improvement = (before_cls - after_cls) / before_cls
    return max(-1.0, min(1.0, improvement))


def compute_compositor_reward(
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> float:
    """
    Compute reward based on compositor efficiency.

    Considers GPU memory, layer count, and paint counts.
    """
    def score_compositor(data: Dict[str, Any]) -> float:
        layers = data.get("compositor_layers", [])
        gpu_memory = data.get("total_gpu_memory", 0)
        pending_uploads = data.get("pending_texture_uploads", 0)

        if not layers:
            return 0.0

        # Count expensive compositing reasons
        expensive_reasons = {'transform3D', 'video', 'canvas', 'filter', 'backdrop_filter'}
        expensive_count = sum(
            1 for layer in layers
            for reason in layer.get("compositingReasons", [])
            if reason in expensive_reasons
        )

        total_paint_count = sum(layer.get("paintCount", 0) for layer in layers)

        # Weighted score: GPU memory is most important
        return (
            gpu_memory / 1000 +  # Normalize to KB
            len(layers) * 100 +
            expensive_count * 500 +
            total_paint_count * 10 +
            pending_uploads * 200
        )

    before_score = score_compositor(before)
    after_score = score_compositor(after)

    if before_score == 0:
        return 0.0

    improvement = (before_score - after_score) / before_score
    return max(-1.0, min(1.0, improvement))


def compute_touch_fidelity_reward(
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> float:
    """
    Compute reward based on touch event handling quality.

    Events that are properly handled and don't trigger unexpected behavior = better.
    """
    after_traces = after.get("touch_traces", [])

    if not after_traces:
        return 1.0  # No touch events, assume fine

    # Count well-handled events
    handled_count = sum(1 for t in after_traces if t.get("wasHandled", False))
    unexpected_scroll = sum(1 for t in after_traces if t.get("triggeredScroll", False))
    unexpected_nav = sum(1 for t in after_traces if t.get("triggeredNavigation", False))

    total = len(after_traces)
    if total == 0:
        return 1.0

    # Reward handled events, penalize unexpected side effects
    base_score = handled_count / total
    penalty = (unexpected_scroll + unexpected_nav * 2) / total * 0.3

    return max(0.0, min(1.0, base_score - penalty))


def compute_chromiumrl_reward(
    before_signals: Dict[str, Any],
    after_signals: Dict[str, Any],
    layout_weight: float = 0.30,
    cls_weight: float = 0.30,
    compositor_weight: float = 0.20,  # Re-enabled after warmup fix verified working
    touch_weight: float = 0.20,
) -> ChromiumRLReward:
    """
    Compute combined ChromiumRL reward.

    Args:
        before_signals: All ChromiumRL signals before fix
        after_signals: All ChromiumRL signals after fix
        layout_weight: Weight for layout timing reward
        cls_weight: Weight for CLS attribution reward
        compositor_weight: Weight for compositor reward
        touch_weight: Weight for touch fidelity reward

    Returns:
        ChromiumRLReward with individual and combined scores
    """
    # Log input signal summary
    logger.info(
        f"[ChromiumRL Reward] Computing reward from signals:\n"
        f"  BEFORE: layout_elements={len(before_signals.get('layout_elements', []))}, "
        f"compositor_layers={len(before_signals.get('compositor_layers', []))}, "
        f"gpu={before_signals.get('total_gpu_memory', 0) / 1024:.1f}KB, "
        f"cls={before_signals.get('total_cls', 0.0):.4f}\n"
        f"  AFTER:  layout_elements={len(after_signals.get('layout_elements', []))}, "
        f"compositor_layers={len(after_signals.get('compositor_layers', []))}, "
        f"gpu={after_signals.get('total_gpu_memory', 0) / 1024:.1f}KB, "
        f"cls={after_signals.get('total_cls', 0.0):.4f}"
    )

    # Compute individual rewards with logging
    layout_reward = compute_layout_timing_reward(before_signals, after_signals)
    logger.info(f"[ChromiumRL Reward] Layout timing reward: {layout_reward:.4f}")

    cls_reward = compute_cls_attribution_reward(before_signals, after_signals)
    logger.info(f"[ChromiumRL Reward] CLS attribution reward: {cls_reward:.4f}")

    compositor_reward = compute_compositor_reward(before_signals, after_signals)
    logger.info(f"[ChromiumRL Reward] Compositor reward: {compositor_reward:.4f}")

    touch_reward = compute_touch_fidelity_reward(before_signals, after_signals)
    logger.info(f"[ChromiumRL Reward] Touch fidelity reward: {touch_reward:.4f}")

    # Compute weighted total
    total = (
        layout_weight * layout_reward +
        cls_weight * cls_reward +
        compositor_weight * compositor_reward +
        touch_weight * touch_reward
    )

    logger.info(
        f"[ChromiumRL Reward] Weighted total: {total:.4f} "
        f"(layout={layout_weight}*{layout_reward:.2f} + cls={cls_weight}*{cls_reward:.2f} + "
        f"compositor={compositor_weight}*{compositor_reward:.2f} + touch={touch_weight}*{touch_reward:.2f})"
    )

    return ChromiumRLReward(
        layout_timing=layout_reward,
        cls_attribution=cls_reward,
        compositor=compositor_reward,
        touch_fidelity=touch_reward,
        total=total,
        frame_metrics_before=before_signals.get("frame_metrics", {}),
        frame_metrics_after=after_signals.get("frame_metrics", {}),
        total_cls_before=before_signals.get("total_cls", 0.0),
        total_cls_after=after_signals.get("total_cls", 0.0),
        gpu_memory_before=before_signals.get("total_gpu_memory", 0),
        gpu_memory_after=after_signals.get("total_gpu_memory", 0),
    )


def compute_chromiumrl_absolute_quality(
    signals: Dict[str, Any],
    layout_weight: float = 0.15,
    cls_weight: float = 0.15,
    compositor_weight: float = 0.10,
    touch_weight: float = 0.10,
    # NEW: Weights for granular signals
    paint_weight: float = 0.10,
    style_weight: float = 0.10,
    layer_weight: float = 0.10,
    gpu_weight: float = 0.10,
    lcp_weight: float = 0.10,
) -> ChromiumRLReward:
    """
    Compute absolute quality score for ChromiumRL signals (not improvement).

    Used for Design2Code where there's no "before" state to compare against.
    Scores are based on absolute thresholds for good performance.

    NEW (2026-01-09): Added granular signals with finer thresholds to create
    more variance for RL training:
    - paint_time: Paint efficiency with 10-100ms range
    - style_recalc: Style recalc with 5-50ms range
    - layer_count: Compositor layers with 5-30 range
    - gpu_memory: GPU memory with 10-100MB range
    - lcp: Largest Contentful Paint with 1-4s range

    Args:
        signals: ChromiumRL signals from the rendered page
        *_weight: Weights for each signal component

    Returns:
        ChromiumRLReward with individual and combined scores
    """
    logger.info("[ChromiumRL Absolute Quality] Computing quality metrics with granular signals...")

    frame_metrics = signals.get("frame_metrics", {})
    layers = signals.get("compositor_layers", [])
    gpu_memory_kb = signals.get("total_gpu_memory", 0) / 1024
    num_layers = len(layers)
    total_cls = signals.get("total_cls", 0.0)
    touch_traces = signals.get("touch_traces", [])

    # === ORIGINAL SIGNALS (with adjusted thresholds for more variance) ===

    # Layout timing: Combined timing with finer thresholds
    total_layout_time = (
        frame_metrics.get("totalLayoutTimeMs", 0) +
        frame_metrics.get("totalStyleRecalcTimeMs", 0) +
        frame_metrics.get("totalPaintTimeMs", 0)
    )
    # Score: Linear from 1.0 at 0ms to 0.0 at 200ms
    layout_reward = max(0.0, 1.0 - total_layout_time / 200.0)
    logger.info(f"[ChromiumRL] Layout timing: {total_layout_time:.1f}ms -> {layout_reward:.4f}")

    # CLS: Finer thresholds
    # Score: 1.0 at 0, linear to 0.0 at 0.25
    cls_reward = max(0.0, 1.0 - total_cls / 0.25)
    logger.info(f"[ChromiumRL] CLS: {total_cls:.4f} -> {cls_reward:.4f}")

    # Compositor: Combine layer efficiency and expensive compositing
    expensive_reasons = {'transform3D', 'video', 'canvas', 'filter', 'backdrop_filter'}
    expensive_count = sum(
        1 for layer in layers
        for reason in layer.get("compositingReasons", [])
        if reason in expensive_reasons
    )
    # Score based on expensive layer ratio
    compositor_reward = max(0.0, 1.0 - (expensive_count / max(num_layers, 1)) * 2)
    logger.info(f"[ChromiumRL] Compositor: {expensive_count} expensive of {num_layers} layers -> {compositor_reward:.4f}")

    # Touch fidelity
    if not touch_traces:
        touch_reward = 1.0
    else:
        handled_count = sum(1 for t in touch_traces if t.get("wasHandled", False))
        total = len(touch_traces)
        touch_reward = handled_count / total if total > 0 else 1.0
    logger.info(f"[ChromiumRL] Touch: {len(touch_traces)} traces -> {touch_reward:.4f}")

    # === NEW GRANULAR SIGNALS (for more variance) ===

    # Paint time: Finer granularity, 0-100ms range
    paint_time_ms = frame_metrics.get("totalPaintTimeMs", 0)
    # Score: 1.0 at 0ms, linear to 0.0 at 100ms
    paint_reward = max(0.0, 1.0 - paint_time_ms / 100.0)
    logger.info(f"[ChromiumRL] Paint time: {paint_time_ms:.1f}ms -> {paint_reward:.4f}")

    # Style recalc: Finer granularity, 0-50ms range
    style_recalc_ms = frame_metrics.get("totalStyleRecalcTimeMs", 0)
    # Score: 1.0 at 0ms, linear to 0.0 at 50ms
    style_reward = max(0.0, 1.0 - style_recalc_ms / 50.0)
    logger.info(f"[ChromiumRL] Style recalc: {style_recalc_ms:.1f}ms -> {style_reward:.4f}")

    # Layer count: 5-30 range for variance
    # Score: 1.0 at <=5 layers, linear to 0.0 at 30 layers
    if num_layers <= 5:
        layer_reward = 1.0
    elif num_layers >= 30:
        layer_reward = 0.0
    else:
        layer_reward = 1.0 - (num_layers - 5) / 25.0
    logger.info(f"[ChromiumRL] Layer count: {num_layers} -> {layer_reward:.4f}")

    # GPU memory: 10-100MB range for variance
    gpu_memory_mb = gpu_memory_kb / 1024
    # Score: 1.0 at <=10MB, linear to 0.0 at 100MB
    if gpu_memory_mb <= 10:
        gpu_reward = 1.0
    elif gpu_memory_mb >= 100:
        gpu_reward = 0.0
    else:
        gpu_reward = 1.0 - (gpu_memory_mb - 10) / 90.0
    logger.info(f"[ChromiumRL] GPU memory: {gpu_memory_mb:.1f}MB -> {gpu_reward:.4f}")

    # LCP: Largest Contentful Paint, 1-4s range (Google thresholds)
    lcp_ms = frame_metrics.get("largestContentfulPaint", 0)
    # Score: 1.0 at <=1000ms (good), linear to 0.0 at 4000ms (poor)
    if lcp_ms <= 1000:
        lcp_reward = 1.0
    elif lcp_ms >= 4000:
        lcp_reward = 0.0
    else:
        lcp_reward = 1.0 - (lcp_ms - 1000) / 3000.0
    logger.info(f"[ChromiumRL] LCP: {lcp_ms:.0f}ms -> {lcp_reward:.4f}")

    # Compute weighted total with all signals
    total = (
        layout_weight * layout_reward +
        cls_weight * cls_reward +
        compositor_weight * compositor_reward +
        touch_weight * touch_reward +
        paint_weight * paint_reward +
        style_weight * style_reward +
        layer_weight * layer_reward +
        gpu_weight * gpu_reward +
        lcp_weight * lcp_reward
    )

    logger.info(f"[ChromiumRL] Weighted total: {total:.4f}")

    return ChromiumRLReward(
        # Original signals
        layout_timing=layout_reward,
        cls_attribution=cls_reward,
        compositor=compositor_reward,
        touch_fidelity=touch_reward,
        total=total,
        # NEW granular signals
        paint_time=paint_reward,
        style_recalc=style_reward,
        layer_count=layer_reward,
        gpu_memory=gpu_reward,
        lcp=lcp_reward,
        dom_depth=1.0,  # TODO: Implement DOM depth extraction
        # Frame metrics for debugging
        frame_metrics_before={},
        frame_metrics_after=frame_metrics,
        total_cls_before=0.0,
        total_cls_after=total_cls,
        gpu_memory_before=0,
        gpu_memory_after=signals.get("total_gpu_memory", 0),
        # Raw values for analysis
        raw_paint_time_ms=paint_time_ms,
        raw_style_recalc_ms=style_recalc_ms,
        raw_layer_count=num_layers,
        raw_gpu_memory_kb=gpu_memory_kb,
        raw_lcp_ms=lcp_ms,
    )


def get_chromiumrl_issues(
    signals: Dict[str, Any],
    layout_threshold_ms: float = 100.0,
    cls_threshold: float = 0.1,
    memory_threshold_mb: float = 50.0,
) -> List[str]:
    """
    Get human-readable list of ChromiumRL issues.

    Args:
        signals: ChromiumRL signals to analyze
        layout_threshold_ms: Max acceptable layout time per element
        cls_threshold: Max acceptable total CLS
        memory_threshold_mb: Max acceptable GPU memory

    Returns:
        List of issue descriptions
    """
    issues = []

    # Check frame metrics
    metrics = signals.get("frame_metrics", {})
    total_layout = metrics.get("totalLayoutTimeMs", 0)
    if total_layout > layout_threshold_ms:
        issues.append(f"Slow total layout: {total_layout:.1f}ms (threshold: {layout_threshold_ms}ms)")

    lcp = metrics.get("largestContentfulPaint", 0)
    if lcp > 2500:  # Google's LCP threshold
        issues.append(f"Poor LCP: {lcp:.0f}ms (should be < 2500ms)")

    tbt = metrics.get("totalBlockingTime", 0)
    if tbt > 200:  # Google's TBT threshold
        issues.append(f"High blocking time: {tbt:.0f}ms (should be < 200ms)")

    # Check individual slow elements
    for elem in signals.get("layout_elements", []):
        layout_time = elem.get("layoutTimeMs", 0)
        if layout_time > layout_threshold_ms:
            selector = elem.get("selectorPath", elem.get("tagName", "unknown"))
            issues.append(f"Slow element layout: {selector} took {layout_time:.1f}ms")

    # Check CLS
    total_cls = signals.get("total_cls", 0.0)
    if total_cls > cls_threshold:
        issues.append(f"High CLS: {total_cls:.3f} (should be < {cls_threshold})")

    # Check CLS sources
    for entry in signals.get("cls_entries", []):
        for source in entry.get("sources", []):
            source_type = source.get("sourceType", "unknown")
            if source_type in ("ad_injection", "dynamic_content"):
                desc = source.get("description", "")
                issues.append(f"CLS caused by {source_type}: {desc}")

    # Check GPU memory
    gpu_memory = signals.get("total_gpu_memory", 0)
    memory_mb = gpu_memory / (1024 * 1024)
    if memory_mb > memory_threshold_mb:
        issues.append(f"High GPU memory: {memory_mb:.1f}MB (threshold: {memory_threshold_mb}MB)")

    # Check compositor layers with expensive reasons
    expensive_reasons = {'transform3D', 'video', 'canvas', 'filter', 'backdrop_filter'}
    for layer in signals.get("compositor_layers", []):
        reasons = set(layer.get("compositingReasons", []))
        expensive = reasons & expensive_reasons
        if expensive and layer.get("gpuMemoryBytes", 0) > 5 * 1024 * 1024:  # > 5MB
            selector = layer.get("ownerSelector", f"layer-{layer.get('layerId', '?')}")
            mem_mb = layer.get("gpuMemoryBytes", 0) / (1024 * 1024)
            issues.append(f"Expensive layer: {selector} uses {mem_mb:.1f}MB ({', '.join(expensive)})")

    return issues


# ============================================================================
# CDP-Level Capture Stubs (Future Implementation)
# ============================================================================
# These functions are placeholders for future ChromiumRL CDP-level features.
# They return stub values (0, empty dict, etc.) for now.
# TODO: Implement these when WootzApp ChromiumRL domain supports them.


async def capture_dom_snapshot(cdp_client, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Capture full DOM snapshot via DOMSnapshot.captureSnapshot.
    """
    try:
        # Enable DOMSnapshot if needed
        # result = await cdp_client.send("DOMSnapshot.enable", {}, session_id=session_id)
        
        result = await cdp_client.send(
            "DOMSnapshot.captureSnapshot", 
            {"computedStyles": []}, 
            session_id=session_id
        )
        return result
    except Exception as e:
        logger.error(f"Failed to capture DOM snapshot: {e}")
        return {}


async def capture_dom_hash(cdp_client, session_id: Optional[str] = None) -> str:
    """
    Capture stable DOM content hash via CDP.
    """
    try:
        import hashlib
        snapshot = await capture_dom_snapshot(cdp_client, session_id=session_id)
        # Serialize snapshot to stable string for hashing
        # Focus on structure and text content
        content = str(snapshot.get("documents", []))
        return hashlib.md5(content.encode()).hexdigest()
    except Exception as e:
        logger.error(f"Failed to capture DOM hash: {e}")
        return ""


async def capture_accessibility_tree(cdp_client, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Capture accessibility tree via Accessibility.getFullAXTree.
    """
    try:
        result = await cdp_client.send(
            "Accessibility.getFullAXTree",
            {},
            session_id=session_id,
        )
        return result
    except Exception as e:
        logger.error(f"Failed to capture accessibility tree: {e}")
        return {}


async def capture_layout_metrics(cdp_client, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Capture CSS layout metrics via CSS.getLayoutTreeAndStyles.
    """
    try:
        result = await cdp_client.send(
            "CSS.getLayoutTreeAndStyles",
            {"computedStyleWhitelist": []},
            session_id=session_id
        )
        return result
    except Exception as e:
        logger.error(f"Failed to capture layout metrics: {e}")
        return {}


async def capture_paint_profile(cdp_client, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Capture paint profiling data via LayerTree domain.
    """
    try:
        await cdp_client.send("LayerTree.enable", {}, session_id=session_id)
        # Capture a brief profile
        return {"status": "layer_tree_enabled"}
    except Exception as e:
        logger.error(f"Failed to enable paint profiling: {e}")
        return {}


async def capture_network_metrics(cdp_client, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Capture network performance metrics via Network/Performance domains.
    """
    try:
        result = await cdp_client.send("Performance.getMetrics", {}, session_id=session_id)
        return {"metrics": result.get("metrics", [])}
    except Exception as e:
        logger.error(f"Failed to capture network metrics: {e}")
        return {}


async def capture_memory_metrics(cdp_client, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Capture memory usage metrics via Memory domain.
    """
    try:
        result = await cdp_client.send("Memory.getDOMCounters", {}, session_id=session_id)
        return result
    except Exception as e:
        logger.error(f"Failed to capture memory metrics: {e}")
        return {}


async def capture_coverage_metrics(cdp_client, session_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Capture JS/CSS coverage via Profiler/CSS domains.
    """
    try:
        await cdp_client.send("Profiler.enable", {}, session_id=session_id)
        await cdp_client.send("Profiler.start", {}, session_id=session_id)
        # Just enabling for now
        return {"status": "profiler_started"}
    except Exception as e:
        logger.error(f"Failed to enable coverage metrics: {e}")
        return {}


# ============================================================================
# Grid-Based Reward Functions (for Griddly Games)
# ============================================================================

async def capture_grid_state(
    cdp_client,
    selector: str = "#game-state",
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Capture grid state from DOM element for Griddly games.
    
    Args:
        cdp_client: CDP client connected to WootzApp
        selector: CSS selector for grid container
        session_id: Optional session ID for tab targeting
        
    Returns:
        Dict with grid, width, height, avatarChar, avatarPosition
    """
    try:
        result = await cdp_client.chromium_rl_capture_grid_state(
            selector=selector,
            session_id=session_id,
        )
        return result
    except Exception as e:
        logger.error(f"Failed to capture grid state: {e}")
        return {}


async def compute_grid_reward(
    cdp_client,
    previous_grid: list,
    current_grid: list,
    yaml_rules: Optional[str] = None,
    session_id: Optional[str] = None,
) -> float:
    """
    Compute reward based on grid state difference.
    
    This implements the State-Difference Method from REWARD_STRATEGY.md:
    1. Compares T0 vs T1 grid states
    2. Detects avatar interactions (e.g., Avatar + Key)
    3. Detects object transformations (e.g., Box disappears into Hole)
    4. Detects win/lose conditions
    
    Args:
        cdp_client: CDP client connected to WootzApp
        previous_grid: Previous grid state (T0)
        current_grid: Current grid state (T1)
        yaml_rules: Optional JSON-encoded reward rules
        session_id: Optional session ID for tab targeting
        
    Returns:
        Computed reward value
    """
    try:
        result = await cdp_client.chromium_rl_compute_grid_reward(
            previous_grid=previous_grid,
            current_grid=current_grid,
            yaml_rules=yaml_rules,
            session_id=session_id,
        )
        
        reward = result.get("reward", 0.0)
        info = result.get("info", {})
        
        logger.info(f"Grid reward computed: {reward} | Info: {info}")
        return reward
        
    except Exception as e:
        logger.error(f"Failed to compute grid reward: {e}")
        return 0.0


async def load_grid_reward_rules(
    cdp_client,
    game_name: str,
    custom_rules: Optional[Dict] = None,
    session_id: Optional[str] = None,
) -> bool:
    """
    Load reward rules for a specific Griddly game.
    
    Args:
        cdp_client: CDP client connected to WootzApp
        game_name: Name of the game (e.g., 'zelda', 'sokoban', 'cook_me_pasta')
        custom_rules: Optional custom rules dict
        session_id: Optional session ID for tab targeting
        
    Returns:
        True if rules loaded successfully
    """
    import json
    
    # Predefined game rules (extracted from YAML reward values)
    game_rules = {
        # Zelda games - collect keys, avoid spiders
        "zelda": {
            "rules": [
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Avatar collects key"},
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Avatar reaches goal"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Avatar killed by spider"},
                {"subject": "3", "target": "A", "reward": -1.0, "description": "Spider attacks avatar"},
            ]
        },
        "zelda_sequential": {
            "rules": [
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Collect key"},
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Unlock goal with key"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Killed by spider"},
                {"subject": "3", "target": "A", "reward": -1.0, "description": "Spider attacks"},
            ]
        },
        "zelda_partially_observable": {
            "rules": [
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Collect key"},
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Reach goal"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Killed by spider"},
            ]
        },
        
        # Sokoban - push boxes into holes
        "sokoban": {
            "rules": [
                {"subject": "b", "target": "h", "reward": 1.0, "description": "Box pushed into hole"},
            ]
        },
        
        # ZenPuzzle - walk on all untouched tiles
        "zenpuzzle": {
            "rules": [
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Walk on untouched tile"},
            ]
        },
        "zenpuzzle_partially_observable": {
            "rules": [
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Walk on untouched tile"},
            ]
        },
        
        # Cook Me Pasta - crafting game
        "cookmepasta": {
            "rules": [
                {"subject": "w", "target": "p", "reward": 4.0, "description": "Boiling water + raw pasta"},
                {"subject": "p", "target": "w", "reward": 4.0, "description": "Raw pasta + boiling water"},
                {"subject": "t", "target": "o", "reward": 4.0, "description": "Tomato + tuna sauce"},
                {"subject": "o", "target": "t", "reward": 4.0, "description": "Tuna + tomato sauce"},
                {"subject": "c", "target": "s", "reward": 17.0, "description": "Cooked pasta + sauce = meal"},
                {"subject": "s", "target": "c", "reward": 17.0, "description": "Sauce + cooked pasta = meal"},
            ]
        },
        
        # Spider Nest - collect gems, avoid spiders
        "spider_nest": {
            "rules": [
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Collect gem"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Killed by spider"},
                {"subject": "A", "target": "L", "reward": -1.0, "description": "Step in lava"},
            ]
        },
        
        # Labyrinth - reach exit, avoid traps
        "labyrinth": {
            "rules": [
                {"subject": "A", "target": "x", "reward": 1.0, "description": "Reach exit"},
                {"subject": "A", "target": "t", "reward": -1.0, "description": "Hit spike trap"},
            ]
        },
        
        # Bait - fill holes with boxes
        "bait": {
            "rules": [
                {"subject": "b", "target": "h", "reward": 1.0, "description": "Box fills hole"},
                {"subject": "A", "target": "h", "reward": -1.0, "description": "Avatar falls in hole"},
                {"subject": "A", "target": "m", "reward": 1.0, "description": "Collect mushroom"},
                {"subject": "A", "target": "g", "reward": 5.0, "description": "Unlock goal"},
            ]
        },
        "bait_keys": {
            "rules": [
                {"subject": "b", "target": "h", "reward": 1.0, "description": "Box fills hole"},
                {"subject": "A", "target": "h", "reward": -1.0, "description": "Fall in hole"},
                {"subject": "A", "target": "m", "reward": 1.0, "description": "Collect mushroom"},
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Collect key"},
                {"subject": "A", "target": "g", "reward": 5.0, "description": "Unlock goal"},
            ]
        },
        
        # Butterflies - catch butterflies, avoid spiders
        "butterflies": {
            "rules": [
                {"subject": "c", "target": "b", "reward": 1.0, "description": "Catcher catches butterfly"},
                {"subject": "s", "target": "c", "reward": -10.0, "description": "Spider kills catcher"},
                {"subject": "s", "target": "b", "reward": -1.0, "description": "Spider eats butterfly"},
            ]
        },
        
        # Clusters - colored boxes on colored blocks
        "clusters": {
            "rules": [
                {"subject": "B", "target": "b", "reward": 1.0, "description": "Blue box on blue block"},
                {"subject": "R", "target": "r", "reward": 1.0, "description": "Red box on red block"},
                {"subject": "G", "target": "g", "reward": 1.0, "description": "Green box on green block"},
                {"subject": "A", "target": "s", "reward": -1.0, "description": "Hit spike"},
            ]
        },
        
        # Foragers - harvest potions
        "foragers": {
            "rules": [
                {"subject": "h", "target": "p", "reward": 1.0, "description": "Harvester gathers potion"},
            ]
        },
        
        # Push Mania - avoid holes
        "push_mania": {
            "rules": [
                {"subject": "p", "target": "h", "reward": -1.0, "description": "Pusher falls in hole"},
            ]
        },
        
        # MiniGrid variants - simple goal reaching
        "minigrid_doggo": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
            ]
        },
        "minigrid_drunkdwarf": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
            ]
        },
        "minigrid_eyeball": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
            ]
        },
        "minigrid_spiders": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
                {"subject": "A", "target": "S", "reward": -1.0, "description": "Hit by spider"},
            ]
        },
    }
    
    # Normalize game name (remove 'griddly_' prefix, replace underscores/hyphens)
    normalized_name = game_name.lower().replace("griddly_", "").replace("-", "_")
    
    # Use custom rules if provided, otherwise use predefined
    rules_dict = custom_rules if custom_rules else game_rules.get(normalized_name, {"rules": []})
    
    if not rules_dict.get("rules"):
        logger.warning(f"No rules defined for game: {game_name} (normalized: {normalized_name})")
        logger.info(f"Available games: {list(game_rules.keys())}")
        return False
    
    try:
        rules_json = json.dumps(rules_dict)
        result = await cdp_client.chromium_rl_load_grid_reward_rules(
            rules_json=rules_json,
            session_id=session_id,
        )
        
        success = result.get("success", False)
        rule_count = result.get("ruleCount", 0)
        
        if success:
            logger.info(f"Loaded {rule_count} reward rules for {game_name}")
        else:
            logger.error(f"Failed to load reward rules for {game_name}")
            
        return success
        
    except Exception as e:
        logger.error(f"Failed to load grid reward rules: {e}")
        return False
# CDPPool Integration
# ============================================================================
# These functions enable ChromiumRL signal collection via a shared CDPPool
# instead of direct CDPClient access. Used by EnvActor in pool mode.


async def collect_all_chromiumrl_signals_via_pool(
    cdp_pool_handle,
    session_id: str,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Collect all ChromiumRL signals via a shared CDPPool.

    This is the CDPPool-compatible version of collect_all_chromiumrl_signals().
    Instead of using a direct CDPClient, it routes all CDP commands through
    the shared pool's send() method.

    Args:
        cdp_pool_handle: Ray actor handle to CDPPool
        session_id: Session ID for routing to correct BrowserContext
        strict: If True, raise exception on signal collection failures

    Returns:
        Dict containing all signal types (same format as collect_all_chromiumrl_signals)
    """
    import ray

    errors = []
    signals = {
        "touch_traces": [],
        "touch_total_events": 0,
        "layout_elements": [],
        "frame_metrics": {},
        "cls_entries": [],
        "total_cls": 0.0,
        "cls_exceeds_threshold": False,
        "compositor_layers": [],
        "total_gpu_memory": 0,
        "pending_texture_uploads": 0,
    }

    # Get frame ID
    frame_id = None
    try:
        result = await ray.get(
            cdp_pool_handle.send.remote("Page.getFrameTree", {}, session_id)
        )
        frame_tree = result.get("frameTree", {})
        frame = frame_tree.get("frame", {})
        frame_id = frame.get("id", "")
        logger.debug(f"[ChromiumRL Pool] Got main frame ID: {frame_id}")
    except Exception as e:
        errors.append(f"Failed to get frame ID: {e}")
        logger.error(f"[ChromiumRL Pool] ERROR getting frame ID: {e}")

    # Collect touch traces
    try:
        result = await ray.get(
            cdp_pool_handle.send.remote("ChromiumRL.getTouchTraces", {}, session_id)
        )
        signals["touch_traces"] = result.get("traces", [])
        signals["touch_total_events"] = result.get("totalEvents", 0)
        logger.info(
            f"[ChromiumRL Pool] Touch traces: {len(signals['touch_traces'])} traces, "
            f"{signals['touch_total_events']} events"
        )
    except Exception as e:
        errors.append(f"Touch traces failed: {e}")
        logger.debug(f"[ChromiumRL Pool] Touch traces not available: {e}")

    # Collect layout timings
    if frame_id:
        try:
            result = await ray.get(
                cdp_pool_handle.send.remote(
                    "ChromiumRL.getLayoutTimings",
                    {"frameId": frame_id},
                    session_id
                )
            )
            signals["layout_elements"] = result.get("elements", [])
            signals["frame_metrics"] = result.get("frameMetrics", {})
            logger.info(
                f"[ChromiumRL Pool] Layout timings: {len(signals['layout_elements'])} elements"
            )
        except Exception as e:
            errors.append(f"Layout timings failed: {e}")
            logger.debug(f"[ChromiumRL Pool] Layout timings not available: {e}")

    # Collect CLS attribution
    try:
        result = await ray.get(
            cdp_pool_handle.send.remote("ChromiumRL.getCLSAttribution", {}, session_id)
        )
        signals["cls_entries"] = result.get("entries", [])
        signals["total_cls"] = result.get("totalCLS", 0.0)
        signals["cls_exceeds_threshold"] = result.get("exceedsGoodThreshold", False)
        logger.info(
            f"[ChromiumRL Pool] CLS attribution: totalCLS={signals['total_cls']:.4f}"
        )
    except Exception as e:
        errors.append(f"CLS attribution failed: {e}")
        logger.debug(f"[ChromiumRL Pool] CLS attribution not available: {e}")

    # Collect compositor layers
    try:
        result = await ray.get(
            cdp_pool_handle.send.remote(
                "ChromiumRL.getCompositorLayers",
                {"includePaintInfo": True, "includeTransforms": False},
                session_id
            )
        )
        signals["compositor_layers"] = result.get("layers", [])
        signals["total_gpu_memory"] = result.get("totalGPUMemory", 0)
        signals["pending_texture_uploads"] = result.get("pendingTextureUploads", 0)
        gpu_kb = signals["total_gpu_memory"] / 1024
        logger.info(
            f"[ChromiumRL Pool] Compositor layers: {len(signals['compositor_layers'])} layers, "
            f"GPU={gpu_kb:.1f}KB"
        )
    except Exception as e:
        errors.append(f"Compositor layers failed: {e}")
        logger.debug(f"[ChromiumRL Pool] Compositor layers not available: {e}")

    # Summary log
    logger.info(
        f"[ChromiumRL Pool] Signal collection complete: "
        f"touch={len(signals['touch_traces'])}, "
        f"layout={len(signals['layout_elements'])}, "
        f"cls={len(signals['cls_entries'])}, "
        f"compositor={len(signals['compositor_layers'])}"
    )

    # If strict mode and any errors, raise exception
    if strict and errors:
        error_msg = f"ChromiumRL signal collection failed: {'; '.join(errors)}"
        logger.error(error_msg)
        raise ChromiumRLSignalCollectionError(error_msg)

    return signals

# Grid-Based Reward Functions (for Griddly Games)
# ============================================================================

async def capture_grid_state(
    cdp_client,
    selector: str = "#game-state",
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Capture grid state from DOM element for Griddly games.
    
    Args:
        cdp_client: CDP client connected to WootzApp
        selector: CSS selector for grid container
        session_id: Optional session ID for tab targeting
        
    Returns:
        Dict with grid, width, height, avatarChar, avatarPosition
    """
    try:
        result = await cdp_client.chromium_rl_capture_grid_state(
            selector=selector,
            session_id=session_id,
        )
        return result
    except Exception as e:
        logger.error(f"Failed to capture grid state: {e}")
        return {}


async def compute_grid_reward(
    cdp_client,
    previous_grid: list,
    current_grid: list,
    yaml_rules: Optional[str] = None,
    session_id: Optional[str] = None,
) -> float:
    """
    Compute reward based on grid state difference.
    
    This implements the State-Difference Method from REWARD_STRATEGY.md:
    1. Compares T0 vs T1 grid states
    2. Detects avatar interactions (e.g., Avatar + Key)
    3. Detects object transformations (e.g., Box disappears into Hole)
    4. Detects win/lose conditions
    
    Args:
        cdp_client: CDP client connected to WootzApp
        previous_grid: Previous grid state (T0)
        current_grid: Current grid state (T1)
        yaml_rules: Optional JSON-encoded reward rules
        session_id: Optional session ID for tab targeting
        
    Returns:
        Computed reward value
    """
    try:
        result = await cdp_client.chromium_rl_compute_grid_reward(
            previous_grid=previous_grid,
            current_grid=current_grid,
            yaml_rules=yaml_rules,
            session_id=session_id,
        )
        
        reward = result.get("reward", 0.0)
        info = result.get("info", {})
        
        logger.info(f"Grid reward computed: {reward} | Info: {info}")
        return reward
        
    except Exception as e:
        logger.error(f"Failed to compute grid reward: {e}")
        return 0.0


async def load_grid_reward_rules(
    cdp_client,
    game_name: str,
    custom_rules: Optional[Dict] = None,
    session_id: Optional[str] = None,
) -> bool:
    """
    Load reward rules for a specific Griddly game.
    
    Args:
        cdp_client: CDP client connected to WootzApp
        game_name: Name of the game (e.g., 'zelda', 'sokoban', 'cook_me_pasta')
        custom_rules: Optional custom rules dict
        session_id: Optional session ID for tab targeting
        
    Returns:
        True if rules loaded successfully
    """
    import json
    
    # Predefined game rules (extracted from YAML reward values)
    game_rules = {
        # Zelda games - collect keys, avoid spiders
        "zelda": {
            "rules": [
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Avatar collects key"},
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Avatar reaches goal"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Avatar killed by spider"},
                {"subject": "3", "target": "A", "reward": -1.0, "description": "Spider attacks avatar"},
            ]
        },
        "zelda_sequential": {
            "rules": [
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Collect key"},
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Unlock goal with key"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Killed by spider"},
                {"subject": "3", "target": "A", "reward": -1.0, "description": "Spider attacks"},
            ]
        },
        "zelda_partially_observable": {
            "rules": [
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Collect key"},
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Reach goal"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Killed by spider"},
            ]
        },
        
        # Sokoban - push boxes into holes
        "sokoban": {
            "rules": [
                {"subject": "b", "target": "h", "reward": 1.0, "description": "Box pushed into hole"},
            ]
        },
        
        # ZenPuzzle - walk on all untouched tiles
        "zenpuzzle": {
            "rules": [
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Walk on untouched tile"},
            ]
        },
        "zenpuzzle_partially_observable": {
            "rules": [
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Walk on untouched tile"},
            ]
        },
        
        # Cook Me Pasta - crafting game
        "cookmepasta": {
            "rules": [
                {"subject": "w", "target": "p", "reward": 4.0, "description": "Boiling water + raw pasta"},
                {"subject": "p", "target": "w", "reward": 4.0, "description": "Raw pasta + boiling water"},
                {"subject": "t", "target": "o", "reward": 4.0, "description": "Tomato + tuna sauce"},
                {"subject": "o", "target": "t", "reward": 4.0, "description": "Tuna + tomato sauce"},
                {"subject": "c", "target": "s", "reward": 17.0, "description": "Cooked pasta + sauce = meal"},
                {"subject": "s", "target": "c", "reward": 17.0, "description": "Sauce + cooked pasta = meal"},
            ]
        },
        
        # Spider Nest - collect gems, avoid spiders
        "spider_nest": {
            "rules": [
                {"subject": "A", "target": "g", "reward": 1.0, "description": "Collect gem"},
                {"subject": "A", "target": "3", "reward": -1.0, "description": "Killed by spider"},
                {"subject": "A", "target": "L", "reward": -1.0, "description": "Step in lava"},
            ]
        },
        
        # Labyrinth - reach exit, avoid traps
        "labyrinth": {
            "rules": [
                {"subject": "A", "target": "x", "reward": 1.0, "description": "Reach exit"},
                {"subject": "A", "target": "t", "reward": -1.0, "description": "Hit spike trap"},
            ]
        },
        
        # Bait - fill holes with boxes
        "bait": {
            "rules": [
                {"subject": "b", "target": "h", "reward": 1.0, "description": "Box fills hole"},
                {"subject": "A", "target": "h", "reward": -1.0, "description": "Avatar falls in hole"},
                {"subject": "A", "target": "m", "reward": 1.0, "description": "Collect mushroom"},
                {"subject": "A", "target": "g", "reward": 5.0, "description": "Unlock goal"},
            ]
        },
        "bait_keys": {
            "rules": [
                {"subject": "b", "target": "h", "reward": 1.0, "description": "Box fills hole"},
                {"subject": "A", "target": "h", "reward": -1.0, "description": "Fall in hole"},
                {"subject": "A", "target": "m", "reward": 1.0, "description": "Collect mushroom"},
                {"subject": "A", "target": "+", "reward": 1.0, "description": "Collect key"},
                {"subject": "A", "target": "g", "reward": 5.0, "description": "Unlock goal"},
            ]
        },
        
        # Butterflies - catch butterflies, avoid spiders
        "butterflies": {
            "rules": [
                {"subject": "c", "target": "b", "reward": 1.0, "description": "Catcher catches butterfly"},
                {"subject": "s", "target": "c", "reward": -10.0, "description": "Spider kills catcher"},
                {"subject": "s", "target": "b", "reward": -1.0, "description": "Spider eats butterfly"},
            ]
        },
        
        # Clusters - colored boxes on colored blocks
        "clusters": {
            "rules": [
                {"subject": "B", "target": "b", "reward": 1.0, "description": "Blue box on blue block"},
                {"subject": "R", "target": "r", "reward": 1.0, "description": "Red box on red block"},
                {"subject": "G", "target": "g", "reward": 1.0, "description": "Green box on green block"},
                {"subject": "A", "target": "s", "reward": -1.0, "description": "Hit spike"},
            ]
        },
        
        # Foragers - harvest potions
        "foragers": {
            "rules": [
                {"subject": "h", "target": "p", "reward": 1.0, "description": "Harvester gathers potion"},
            ]
        },
        
        # Push Mania - avoid holes
        "push_mania": {
            "rules": [
                {"subject": "p", "target": "h", "reward": -1.0, "description": "Pusher falls in hole"},
            ]
        },
        
        # MiniGrid variants - simple goal reaching
        "minigrid_doggo": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
            ]
        },
        "minigrid_drunkdwarf": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
            ]
        },
        "minigrid_eyeball": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
            ]
        },
        "minigrid_spiders": {
            "rules": [
                {"subject": "A", "target": "G", "reward": 1.0, "description": "Reach goal"},
                {"subject": "A", "target": "S", "reward": -1.0, "description": "Hit by spider"},
            ]
        },
    }
    
    # Normalize game name (remove 'griddly_' prefix, replace underscores/hyphens)
    normalized_name = game_name.lower().replace("griddly_", "").replace("-", "_")
    
    # Use custom rules if provided, otherwise use predefined
    rules_dict = custom_rules if custom_rules else game_rules.get(normalized_name, {"rules": []})
    
    if not rules_dict.get("rules"):
        logger.warning(f"No rules defined for game: {game_name} (normalized: {normalized_name})")
        logger.info(f"Available games: {list(game_rules.keys())}")
        return False
    
    try:
        rules_json = json.dumps(rules_dict)
        result = await cdp_client.chromium_rl_load_grid_reward_rules(
            rules_json=rules_json,
            session_id=session_id,
        )
        
        success = result.get("success", False)
        rule_count = result.get("ruleCount", 0)
        
        if success:
            logger.info(f"Loaded {rule_count} reward rules for {game_name}")
        else:
            logger.error(f"Failed to load reward rules for {game_name}")
            
        return success
        
    except Exception as e:
        logger.error(f"Failed to load grid reward rules: {e}")
        return False
