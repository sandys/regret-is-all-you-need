"""
Composite reward computation combining multiple signal types.

Integrates visual, structural, accessibility, performance, and
error signals into a unified reward for RL training.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class MultiSignalReward:
    """
    Multi-signal reward combining all available signals.

    All scores are normalized to 0.0-1.0 range where 1.0 is best.
    """
    # Visual signals
    visual: float = 0.0             # SSIM screenshot similarity

    # Structural signals
    dom_structure: float = 0.0      # DOM tree Jaccard similarity
    accessibility: float = 0.0     # A11y tree similarity

    # Error signals
    console_errors: float = 1.0     # 1.0 = no errors, 0.0 = many errors

    # Web Vitals signals
    cls: float = 1.0               # Layout stability (1.0 = no shifts)
    lcp: float = 1.0               # Load speed (1.0 = fast)
    inp: float = 1.0               # Responsiveness (1.0 = instant)

    # Layout signals
    layout_similarity: float = 0.0  # DOMSnapshot layout comparison

    # Performance signals
    performance: float = 1.0        # Performance metrics score

    # ChromiumRL signals (WootzApp custom CDP domain)
    chromiumrl_layout: float = 0.0      # Per-element layout timing improvement
    chromiumrl_cls: float = 1.0         # CLS attribution (root cause)
    chromiumrl_compositor: float = 1.0  # GPU compositor efficiency
    chromiumrl_touch: float = 1.0       # Touch event handling fidelity

    # Issues for interpretability
    issues: List[str] = field(default_factory=list)

    # Weights (can be customized)
    _weights: dict = field(default_factory=lambda: {
        "visual": 0.25,
        "dom_structure": 0.12,
        "accessibility": 0.08,
        "console_errors": 0.05,
        "cls": 0.08,
        "lcp": 0.08,
        "inp": 0.04,
        "layout_similarity": 0.08,
        "performance": 0.04,
        # ChromiumRL signals (compositor disabled - getCompositorLayers times out)
        "chromiumrl_layout": 0.06,
        "chromiumrl_cls": 0.06,
        "chromiumrl_compositor": 0.0,  # Disabled
        "chromiumrl_touch": 0.02,
    })

    @property
    def total(self) -> float:
        """Compute weighted total reward."""
        return (
            self._weights["visual"] * self.visual +
            self._weights["dom_structure"] * self.dom_structure +
            self._weights["accessibility"] * self.accessibility +
            self._weights["console_errors"] * self.console_errors +
            self._weights["cls"] * self.cls +
            self._weights["lcp"] * self.lcp +
            self._weights["inp"] * self.inp +
            self._weights["layout_similarity"] * self.layout_similarity +
            self._weights["performance"] * self.performance +
            # ChromiumRL signals
            self._weights["chromiumrl_layout"] * self.chromiumrl_layout +
            self._weights["chromiumrl_cls"] * self.chromiumrl_cls +
            self._weights["chromiumrl_compositor"] * self.chromiumrl_compositor +
            self._weights["chromiumrl_touch"] * self.chromiumrl_touch
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for logging/serialization."""
        return {
            "visual": self.visual,
            "dom_structure": self.dom_structure,
            "accessibility": self.accessibility,
            "console_errors": self.console_errors,
            "cls": self.cls,
            "lcp": self.lcp,
            "inp": self.inp,
            "layout_similarity": self.layout_similarity,
            "performance": self.performance,
            # ChromiumRL signals
            "chromiumrl_layout": self.chromiumrl_layout,
            "chromiumrl_cls": self.chromiumrl_cls,
            "chromiumrl_compositor": self.chromiumrl_compositor,
            "chromiumrl_touch": self.chromiumrl_touch,
            "total": self.total,
            "issues": self.issues,
        }


def composite_reward(
    test_reward: float,
    visual_reward: float,
    test_weight: float = 0.5,
    mode: str = "weighted",
) -> float:
    """
    Combine test and visual rewards into a composite score.

    Legacy function for backwards compatibility.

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


def compute_multi_signal_reward(
    visual: float = 0.0,
    dom_structure: float = 0.0,
    accessibility: float = 0.0,
    console_errors: float = 1.0,
    cls: float = 1.0,
    lcp: float = 1.0,
    inp: float = 1.0,
    layout_similarity: float = 0.0,
    performance: float = 1.0,
    # ChromiumRL signals
    chromiumrl_layout: float = 0.0,
    chromiumrl_cls: float = 1.0,
    chromiumrl_compositor: float = 1.0,
    chromiumrl_touch: float = 1.0,
    issues: List[str] = None,
    weights: dict = None,
) -> MultiSignalReward:
    """
    Compute multi-signal reward with custom weights.

    Args:
        visual: SSIM visual similarity (0.0-1.0)
        dom_structure: DOM tree similarity (0.0-1.0)
        accessibility: Accessibility tree similarity (0.0-1.0)
        console_errors: Console error score (1.0 = no errors)
        cls: CLS reward (1.0 = no layout shift)
        lcp: LCP reward (1.0 = fast load)
        inp: INP reward (1.0 = responsive)
        layout_similarity: Layout comparison score (0.0-1.0)
        performance: Performance metrics score (0.0-1.0)
        chromiumrl_layout: Per-element layout timing improvement (-1.0 to 1.0)
        chromiumrl_cls: CLS attribution improvement (-1.0 to 1.0)
        chromiumrl_compositor: GPU compositor efficiency (-1.0 to 1.0)
        chromiumrl_touch: Touch event handling fidelity (0.0 to 1.0)
        issues: List of human-readable issues
        weights: Custom weight dict (overrides defaults)

    Returns:
        MultiSignalReward with all scores and total
    """
    reward = MultiSignalReward(
        visual=visual,
        dom_structure=dom_structure,
        accessibility=accessibility,
        console_errors=console_errors,
        cls=cls,
        lcp=lcp,
        inp=inp,
        layout_similarity=layout_similarity,
        performance=performance,
        chromiumrl_layout=chromiumrl_layout,
        chromiumrl_cls=chromiumrl_cls,
        chromiumrl_compositor=chromiumrl_compositor,
        chromiumrl_touch=chromiumrl_touch,
        issues=issues or [],
    )

    if weights:
        reward._weights.update(weights)

    return reward


def success_threshold(
    test_reward: float,
    visual_reward: float,
    test_threshold: float = 0.9,
    visual_threshold: float = 0.85,
) -> bool:
    """
    Check if rewards meet success thresholds.

    Legacy function for backwards compatibility.

    Args:
        test_reward: Test pass rate
        visual_reward: Visual similarity score
        test_threshold: Minimum test reward for success
        visual_threshold: Minimum visual reward for success

    Returns:
        True if both thresholds are met
    """
    return test_reward >= test_threshold and visual_reward >= visual_threshold


def multi_signal_success(
    reward: MultiSignalReward,
    min_total: float = 0.8,
    min_visual: float = 0.85,
    max_issues: int = 2,
) -> bool:
    """
    Check if multi-signal reward meets success criteria.

    Args:
        reward: MultiSignalReward to check
        min_total: Minimum total score
        min_visual: Minimum visual similarity
        max_issues: Maximum allowed issues

    Returns:
        True if success criteria met
    """
    return (
        reward.total >= min_total and
        reward.visual >= min_visual and
        len(reward.issues) <= max_issues
    )
