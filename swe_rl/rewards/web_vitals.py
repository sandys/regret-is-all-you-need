"""
Core Web Vitals reward computation.

Converts CLS, LCP, and INP metrics into reward signals for RL training.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


# Thresholds based on Google's Core Web Vitals standards
# Good / Needs Improvement / Poor
CLS_THRESHOLDS = (0.1, 0.25)      # Good < 0.1, Poor > 0.25
LCP_THRESHOLDS = (2500, 4000)     # Good < 2.5s, Poor > 4s (in ms)
INP_THRESHOLDS = (200, 500)       # Good < 200ms, Poor > 500ms
FCP_THRESHOLDS = (1800, 3000)     # Good < 1.8s, Poor > 3s (in ms)


def compute_cls_reward(cls_value: float) -> float:
    """
    Compute reward for Cumulative Layout Shift.

    Lower CLS is better (less visual instability).

    Args:
        cls_value: CLS score (0.0 = no shifts)

    Returns:
        Reward from 0.0 to 1.0 (1.0 = perfect stability)
    """
    if cls_value <= CLS_THRESHOLDS[0]:
        # Good: 0.0 to 0.1 -> reward 1.0 to 0.9
        return 1.0 - (cls_value / CLS_THRESHOLDS[0]) * 0.1
    elif cls_value <= CLS_THRESHOLDS[1]:
        # Needs improvement: 0.1 to 0.25 -> reward 0.9 to 0.5
        progress = (cls_value - CLS_THRESHOLDS[0]) / (CLS_THRESHOLDS[1] - CLS_THRESHOLDS[0])
        return 0.9 - progress * 0.4
    else:
        # Poor: > 0.25 -> reward 0.5 to 0.0
        # Cap at CLS of 1.0 for minimum reward
        excess = min(cls_value - CLS_THRESHOLDS[1], 0.75)
        return max(0.0, 0.5 - (excess / 0.75) * 0.5)


def compute_lcp_reward(lcp_ms: float) -> float:
    """
    Compute reward for Largest Contentful Paint.

    Lower LCP is better (faster load).

    Args:
        lcp_ms: LCP in milliseconds

    Returns:
        Reward from 0.0 to 1.0 (1.0 = instant load)
    """
    if lcp_ms <= 0:
        return 1.0  # Not measured, assume good

    if lcp_ms <= LCP_THRESHOLDS[0]:
        # Good: 0 to 2500ms -> reward 1.0 to 0.9
        return 1.0 - (lcp_ms / LCP_THRESHOLDS[0]) * 0.1
    elif lcp_ms <= LCP_THRESHOLDS[1]:
        # Needs improvement: 2500 to 4000ms -> reward 0.9 to 0.5
        progress = (lcp_ms - LCP_THRESHOLDS[0]) / (LCP_THRESHOLDS[1] - LCP_THRESHOLDS[0])
        return 0.9 - progress * 0.4
    else:
        # Poor: > 4000ms -> reward 0.5 to 0.0
        # Cap at 10000ms for minimum reward
        excess = min(lcp_ms - LCP_THRESHOLDS[1], 6000)
        return max(0.0, 0.5 - (excess / 6000) * 0.5)


def compute_inp_reward(inp_ms: float) -> float:
    """
    Compute reward for Interaction to Next Paint.

    Lower INP is better (more responsive).

    Args:
        inp_ms: INP in milliseconds

    Returns:
        Reward from 0.0 to 1.0 (1.0 = instant response)
    """
    if inp_ms <= 0:
        return 1.0  # No interactions measured, assume good

    if inp_ms <= INP_THRESHOLDS[0]:
        # Good: 0 to 200ms -> reward 1.0 to 0.9
        return 1.0 - (inp_ms / INP_THRESHOLDS[0]) * 0.1
    elif inp_ms <= INP_THRESHOLDS[1]:
        # Needs improvement: 200 to 500ms -> reward 0.9 to 0.5
        progress = (inp_ms - INP_THRESHOLDS[0]) / (INP_THRESHOLDS[1] - INP_THRESHOLDS[0])
        return 0.9 - progress * 0.4
    else:
        # Poor: > 500ms -> reward 0.5 to 0.0
        # Cap at 2000ms for minimum reward
        excess = min(inp_ms - INP_THRESHOLDS[1], 1500)
        return max(0.0, 0.5 - (excess / 1500) * 0.5)


@dataclass
class WebVitalsReward:
    """Web Vitals reward breakdown."""
    cls_reward: float       # Layout stability (1.0 = no shifts)
    lcp_reward: float       # Load speed (1.0 = instant)
    inp_reward: float       # Responsiveness (1.0 = instant)
    total: float            # Weighted combination

    # Raw values for debugging
    cls_value: float = 0.0
    lcp_ms: float = 0.0
    inp_ms: float = 0.0


def compute_web_vitals_reward(
    cls_value: float,
    lcp_ms: float,
    inp_ms: float,
    cls_weight: float = 0.4,
    lcp_weight: float = 0.4,
    inp_weight: float = 0.2,
) -> WebVitalsReward:
    """
    Compute combined Web Vitals reward.

    Args:
        cls_value: Cumulative Layout Shift score
        lcp_ms: Largest Contentful Paint in milliseconds
        inp_ms: Interaction to Next Paint in milliseconds
        cls_weight: Weight for CLS reward
        lcp_weight: Weight for LCP reward
        inp_weight: Weight for INP reward

    Returns:
        WebVitalsReward with individual and combined scores
    """
    cls_reward = compute_cls_reward(cls_value)
    lcp_reward = compute_lcp_reward(lcp_ms)
    inp_reward = compute_inp_reward(inp_ms)

    total = (
        cls_weight * cls_reward +
        lcp_weight * lcp_reward +
        inp_weight * inp_reward
    )

    return WebVitalsReward(
        cls_reward=cls_reward,
        lcp_reward=lcp_reward,
        inp_reward=inp_reward,
        total=total,
        cls_value=cls_value,
        lcp_ms=lcp_ms,
        inp_ms=inp_ms,
    )


def get_vitals_issues(
    cls_value: float,
    lcp_ms: float,
    inp_ms: float,
) -> List[str]:
    """
    Get human-readable list of Web Vitals issues.

    Args:
        cls_value: CLS score
        lcp_ms: LCP in milliseconds
        inp_ms: INP in milliseconds

    Returns:
        List of issue descriptions
    """
    issues = []

    if cls_value > CLS_THRESHOLDS[1]:
        issues.append(f"Poor CLS: {cls_value:.3f} (should be < {CLS_THRESHOLDS[0]})")
    elif cls_value > CLS_THRESHOLDS[0]:
        issues.append(f"CLS needs improvement: {cls_value:.3f} (good is < {CLS_THRESHOLDS[0]})")

    if lcp_ms > LCP_THRESHOLDS[1]:
        issues.append(f"Poor LCP: {lcp_ms:.0f}ms (should be < {LCP_THRESHOLDS[0]}ms)")
    elif lcp_ms > LCP_THRESHOLDS[0]:
        issues.append(f"LCP needs improvement: {lcp_ms:.0f}ms (good is < {LCP_THRESHOLDS[0]}ms)")

    if inp_ms > INP_THRESHOLDS[1]:
        issues.append(f"Poor INP: {inp_ms:.0f}ms (should be < {INP_THRESHOLDS[0]}ms)")
    elif inp_ms > INP_THRESHOLDS[0]:
        issues.append(f"INP needs improvement: {inp_ms:.0f}ms (good is < {INP_THRESHOLDS[0]}ms)")

    return issues
