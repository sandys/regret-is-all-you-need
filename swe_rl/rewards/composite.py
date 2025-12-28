"""
Composite reward computation combining test and visual rewards.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def composite_reward(
    test_reward: float,
    visual_reward: float,
    test_weight: float = 0.5,
    mode: str = "weighted",
) -> float:
    """
    Combine test and visual rewards into a composite score.

    Args:
        test_reward: Reward from test pass rate (0.0 to 1.0)
        visual_reward: Reward from visual similarity (0.0 to 1.0)
        test_weight: Weight for test reward (visual weight = 1 - test_weight)
        mode: Combination mode:
            - "weighted": Weighted average (default)
            - "multiplicative": test * visual (both must be good)
            - "hierarchical": Visual only counts if tests pass (test_reward > 0.5)

    Returns:
        Composite reward from 0.0 to 1.0
    """
    if mode == "weighted":
        return test_weight * test_reward + (1 - test_weight) * visual_reward

    elif mode == "multiplicative":
        return test_reward * visual_reward

    elif mode == "hierarchical":
        # Visual reward only matters if tests are passing
        if test_reward > 0.5:
            return 0.5 * test_reward + 0.5 * visual_reward
        else:
            return 0.5 * test_reward

    else:
        logger.warning(f"Unknown composite mode: {mode}, using weighted")
        return test_weight * test_reward + (1 - test_weight) * visual_reward


def success_threshold(
    test_reward: float,
    visual_reward: float,
    test_threshold: float = 0.9,
    visual_threshold: float = 0.85,
) -> bool:
    """
    Check if rewards meet success thresholds.

    Args:
        test_reward: Test pass rate
        visual_reward: Visual similarity score
        test_threshold: Minimum test reward for success
        visual_threshold: Minimum visual reward for success

    Returns:
        True if both thresholds are met
    """
    return test_reward >= test_threshold and visual_reward >= visual_threshold
