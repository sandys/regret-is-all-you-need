"""
Performance metrics analysis for reward computation.

Uses Chrome DevTools Protocol Performance domain to capture
runtime metrics for performance-aware reward signals.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Performance metrics from CDP Performance.getMetrics."""
    # Timing metrics
    timestamp: float = 0.0
    dom_content_loaded: float = 0.0

    # DOM metrics
    documents: int = 0
    frames: int = 0
    nodes: int = 0
    layout_count: int = 0
    recalc_style_count: int = 0

    # JS metrics
    js_event_listeners: int = 0
    js_heap_used_size: int = 0
    js_heap_total_size: int = 0
    script_duration: float = 0.0

    # Task metrics
    task_duration: float = 0.0
    layout_duration: float = 0.0
    recalc_style_duration: float = 0.0

    @classmethod
    def from_cdp_metrics(cls, metrics: List[Dict[str, Any]]) -> "PerformanceMetrics":
        """Create from CDP Performance.getMetrics result."""
        metric_map = {m["name"]: m["value"] for m in metrics}
        return cls(
            timestamp=metric_map.get("Timestamp", 0),
            dom_content_loaded=metric_map.get("DomContentLoaded", 0),
            documents=int(metric_map.get("Documents", 0)),
            frames=int(metric_map.get("Frames", 0)),
            nodes=int(metric_map.get("Nodes", 0)),
            layout_count=int(metric_map.get("LayoutCount", 0)),
            recalc_style_count=int(metric_map.get("RecalcStyleCount", 0)),
            js_event_listeners=int(metric_map.get("JSEventListeners", 0)),
            js_heap_used_size=int(metric_map.get("JSHeapUsedSize", 0)),
            js_heap_total_size=int(metric_map.get("JSHeapTotalSize", 0)),
            script_duration=metric_map.get("ScriptDuration", 0),
            task_duration=metric_map.get("TaskDuration", 0),
            layout_duration=metric_map.get("LayoutDuration", 0),
            recalc_style_duration=metric_map.get("RecalcStyleDuration", 0),
        )

    def heap_usage_ratio(self) -> float:
        """Get JS heap usage as ratio (0.0 to 1.0)."""
        if self.js_heap_total_size == 0:
            return 0.0
        return self.js_heap_used_size / self.js_heap_total_size


def compare_performance_metrics(
    gold: PerformanceMetrics,
    current: PerformanceMetrics,
) -> Dict[str, float]:
    """
    Compare performance metrics between gold and current.

    Args:
        gold: Gold/baseline performance metrics
        current: Current performance metrics

    Returns:
        Dict with comparison ratios (1.0 = same, >1 = current is higher)
    """
    def safe_ratio(a: float, b: float) -> float:
        if b == 0:
            return 1.0 if a == 0 else float('inf')
        return a / b

    return {
        "node_ratio": safe_ratio(current.nodes, gold.nodes),
        "layout_count_ratio": safe_ratio(current.layout_count, gold.layout_count),
        "script_duration_ratio": safe_ratio(current.script_duration, gold.script_duration),
        "heap_usage_ratio": safe_ratio(current.heap_usage_ratio(), gold.heap_usage_ratio()),
    }


@dataclass
class PerformanceReward:
    """Performance-based reward breakdown."""
    memory_score: float     # Memory efficiency (1.0 = good)
    layout_score: float     # Layout efficiency (1.0 = few layouts)
    script_score: float     # Script efficiency (1.0 = fast scripts)
    total: float            # Combined score


def compute_performance_reward(
    metrics: PerformanceMetrics,
    # Baseline expectations
    max_heap_mb: float = 50.0,
    max_layout_count: int = 100,
    max_script_duration: float = 1.0,
) -> PerformanceReward:
    """
    Compute performance-based reward.

    Args:
        metrics: Current performance metrics
        max_heap_mb: Maximum expected heap size in MB
        max_layout_count: Maximum expected layout count
        max_script_duration: Maximum expected script duration in seconds

    Returns:
        PerformanceReward with breakdown
    """
    # Memory score (penalize high heap usage)
    heap_mb = metrics.js_heap_used_size / (1024 * 1024)
    memory_score = max(0.0, 1.0 - (heap_mb / max_heap_mb))

    # Layout score (penalize many layouts)
    layout_score = max(0.0, 1.0 - (metrics.layout_count / max_layout_count))

    # Script score (penalize long script execution)
    script_score = max(0.0, 1.0 - (metrics.script_duration / max_script_duration))

    # Combined (equal weights)
    total = (memory_score + layout_score + script_score) / 3.0

    return PerformanceReward(
        memory_score=memory_score,
        layout_score=layout_score,
        script_score=script_score,
        total=total,
    )


def compute_performance_comparison_reward(
    gold: PerformanceMetrics,
    current: PerformanceMetrics,
    tolerance: float = 1.2,
) -> float:
    """
    Compute reward by comparing current to gold baseline.

    Rewards current performance that matches or beats gold.

    Args:
        gold: Gold/baseline metrics
        current: Current metrics to compare
        tolerance: How much worse current can be (1.2 = 20% worse is ok)

    Returns:
        Reward from 0.0 to 1.0
    """
    ratios = compare_performance_metrics(gold, current)

    scores = []
    for name, ratio in ratios.items():
        if ratio <= 1.0:
            # Current is same or better
            scores.append(1.0)
        elif ratio <= tolerance:
            # Current is slightly worse (within tolerance)
            progress = (ratio - 1.0) / (tolerance - 1.0)
            scores.append(1.0 - progress * 0.5)
        else:
            # Current is significantly worse
            excess = min(ratio - tolerance, 2.0)
            scores.append(max(0.0, 0.5 - excess * 0.25))

    return sum(scores) / len(scores) if scores else 1.0


def get_performance_issues(
    metrics: PerformanceMetrics,
    heap_threshold_mb: float = 100.0,
    layout_threshold: int = 500,
    script_threshold: float = 2.0,
) -> List[str]:
    """
    Get human-readable list of performance issues.

    Args:
        metrics: Performance metrics
        heap_threshold_mb: Threshold for high memory warning
        layout_threshold: Threshold for high layout count warning
        script_threshold: Threshold for slow scripts warning (seconds)

    Returns:
        List of issue descriptions
    """
    issues = []

    heap_mb = metrics.js_heap_used_size / (1024 * 1024)
    if heap_mb > heap_threshold_mb:
        issues.append(f"High memory usage: {heap_mb:.1f}MB (threshold: {heap_threshold_mb}MB)")

    if metrics.layout_count > layout_threshold:
        issues.append(
            f"Too many layout operations: {metrics.layout_count} "
            f"(threshold: {layout_threshold})"
        )

    if metrics.script_duration > script_threshold:
        issues.append(
            f"Slow script execution: {metrics.script_duration:.2f}s "
            f"(threshold: {script_threshold}s)"
        )

    if metrics.recalc_style_count > layout_threshold:
        issues.append(
            f"Many style recalculations: {metrics.recalc_style_count}"
        )

    return issues


async def capture_performance_metrics(cdp_client) -> Optional[PerformanceMetrics]:
    """
    Capture performance metrics via CDP.

    Args:
        cdp_client: CDPClient instance

    Returns:
        PerformanceMetrics or None on error
    """
    try:
        # Enable Performance domain
        await cdp_client.send("Performance.enable")

        # Get metrics
        result = await cdp_client.send("Performance.getMetrics")
        metrics = result.get("metrics", [])

        return PerformanceMetrics.from_cdp_metrics(metrics)

    except Exception as e:
        logger.error(f"Error capturing performance metrics: {e}")
        return None
