"""
Composite reward computation combining multiple signal types.

Integrates visual, structural, accessibility, performance, and
error signals into a unified reward for RL training.

Signal Categories:
1. Visual - Screenshot SSIM similarity
2. Structural - DOM tree and accessibility tree similarity
3. Semantic - Enhanced multi-dimensional accessibility analysis
4. Performance - Core Web Vitals (CLS, LCP, INP)
5. ChromiumRL - Custom WootzApp instrumentation signals
6. Patch Similarity - Agent diff vs gold patch (Meta SWE-RL)
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class MultiSignalReward:
    """
    Multi-signal reward combining all available signals.

    All scores are normalized to 0.0-1.0 range where 1.0 is best.

    Signal groups:
    - Visual: Screenshot-based similarity
    - Structural: DOM/accessibility tree basic comparison
    - Semantic: Enhanced multi-dimensional accessibility analysis
    - Performance: Core Web Vitals and load metrics
    - ChromiumRL: Custom WootzApp instrumentation signals
    """
    # Visual signals
    visual: float = 0.0             # SSIM screenshot similarity

    # Structural signals (basic)
    dom_structure: float = 0.0      # DOM tree Jaccard similarity
    accessibility: float = 0.0     # A11y tree basic similarity

    # Enhanced Semantic signals (from semantic_reward.py)
    semantic_role_distribution: float = 0.0   # Role type similarity
    semantic_text_content: float = 0.0        # Text content similarity
    semantic_interactive: float = 0.0         # Interactive element matching
    semantic_landmarks: float = 0.0           # Landmark coverage
    semantic_hierarchical: float = 0.0        # Hierarchical structure
    semantic_form_state: float = 0.0          # Form element states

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

    # Patch similarity (Meta SWE-RL)
    patch_similarity: float = 0.0       # Agent diff vs gold patch similarity

    # Issues for interpretability
    issues: List[str] = field(default_factory=list)

    # Weights (can be customized)
    # Total: 1.0, with patch_similarity added at 20%
    # Rebalanced: Visual 15%, Semantic 15%, ChromiumRL 10%, Patch 20%, Other 40%
    _weights: dict = field(default_factory=lambda: {
        # Visual - primary signal (reduced from 0.20 to 0.15)
        "visual": 0.15,
        # Basic structural (kept for backward compatibility, low weight)
        "dom_structure": 0.04,
        "accessibility": 0.0,  # Replaced by semantic signals
        # Enhanced semantic signals (total: 0.15, reduced from 0.20)
        "semantic_role_distribution": 0.03,
        "semantic_text_content": 0.03,
        "semantic_interactive": 0.04,  # Most important semantic signal
        "semantic_landmarks": 0.02,
        "semantic_hierarchical": 0.02,
        "semantic_form_state": 0.01,
        # Error detection
        "console_errors": 0.04,
        # Web Vitals
        "cls": 0.06,
        "lcp": 0.06,
        "inp": 0.03,
        # Layout
        "layout_similarity": 0.06,
        # Performance
        "performance": 0.03,
        # ChromiumRL signals (total: 0.10, reduced from 0.14)
        "chromiumrl_layout": 0.04,
        "chromiumrl_cls": 0.04,
        "chromiumrl_compositor": 0.0,  # Disabled - times out
        "chromiumrl_touch": 0.02,
        # Patch similarity (Meta SWE-RL) - NEW
        "patch_similarity": 0.20,
    })

    @property
    def total(self) -> float:
        """Compute weighted total reward."""
        return (
            # Visual
            self._weights["visual"] * self.visual +
            # Basic structural
            self._weights["dom_structure"] * self.dom_structure +
            self._weights["accessibility"] * self.accessibility +
            # Enhanced semantic signals
            self._weights["semantic_role_distribution"] * self.semantic_role_distribution +
            self._weights["semantic_text_content"] * self.semantic_text_content +
            self._weights["semantic_interactive"] * self.semantic_interactive +
            self._weights["semantic_landmarks"] * self.semantic_landmarks +
            self._weights["semantic_hierarchical"] * self.semantic_hierarchical +
            self._weights["semantic_form_state"] * self.semantic_form_state +
            # Error detection
            self._weights["console_errors"] * self.console_errors +
            # Web Vitals
            self._weights["cls"] * self.cls +
            self._weights["lcp"] * self.lcp +
            self._weights["inp"] * self.inp +
            # Layout
            self._weights["layout_similarity"] * self.layout_similarity +
            # Performance
            self._weights["performance"] * self.performance +
            # ChromiumRL signals
            self._weights["chromiumrl_layout"] * self.chromiumrl_layout +
            self._weights["chromiumrl_cls"] * self.chromiumrl_cls +
            self._weights["chromiumrl_compositor"] * self.chromiumrl_compositor +
            self._weights["chromiumrl_touch"] * self.chromiumrl_touch +
            # Patch similarity (Meta SWE-RL)
            self._weights["patch_similarity"] * self.patch_similarity
        )

    @property
    def semantic_total(self) -> float:
        """Compute total from semantic signals only (for debugging)."""
        return (
            self.semantic_role_distribution +
            self.semantic_text_content +
            self.semantic_interactive +
            self.semantic_landmarks +
            self.semantic_hierarchical +
            self.semantic_form_state
        ) / 6.0  # Average of 6 semantic signals

    @property
    def chromiumrl_total(self) -> float:
        """Compute total from ChromiumRL signals only (for debugging)."""
        # Average of active signals (excluding disabled compositor)
        active = [self.chromiumrl_layout, self.chromiumrl_cls, self.chromiumrl_touch]
        return sum(active) / len(active) if active else 0.0

    @property
    def patch_total(self) -> float:
        """Patch similarity (alias for debugging consistency)."""
        return self.patch_similarity

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging/serialization."""
        return {
            # Visual
            "visual": self.visual,
            # Basic structural
            "dom_structure": self.dom_structure,
            "accessibility": self.accessibility,
            # Enhanced semantic signals
            "semantic_role_distribution": self.semantic_role_distribution,
            "semantic_text_content": self.semantic_text_content,
            "semantic_interactive": self.semantic_interactive,
            "semantic_landmarks": self.semantic_landmarks,
            "semantic_hierarchical": self.semantic_hierarchical,
            "semantic_form_state": self.semantic_form_state,
            "semantic_total": self.semantic_total,
            # Error detection
            "console_errors": self.console_errors,
            # Web Vitals
            "cls": self.cls,
            "lcp": self.lcp,
            "inp": self.inp,
            # Layout
            "layout_similarity": self.layout_similarity,
            # Performance
            "performance": self.performance,
            # ChromiumRL signals
            "chromiumrl_layout": self.chromiumrl_layout,
            "chromiumrl_cls": self.chromiumrl_cls,
            "chromiumrl_compositor": self.chromiumrl_compositor,
            "chromiumrl_touch": self.chromiumrl_touch,
            "chromiumrl_total": self.chromiumrl_total,
            # Patch similarity (Meta SWE-RL)
            "patch_similarity": self.patch_similarity,
            "patch_total": self.patch_total,
            # Totals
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
    # Enhanced semantic signals
    semantic_role_distribution: float = 0.0,
    semantic_text_content: float = 0.0,
    semantic_interactive: float = 0.0,
    semantic_landmarks: float = 0.0,
    semantic_hierarchical: float = 0.0,
    semantic_form_state: float = 0.0,
    # Error signals
    console_errors: float = 1.0,
    # Web Vitals
    cls: float = 1.0,
    lcp: float = 1.0,
    inp: float = 1.0,
    # Layout
    layout_similarity: float = 0.0,
    # Performance
    performance: float = 1.0,
    # ChromiumRL signals
    chromiumrl_layout: float = 0.0,
    chromiumrl_cls: float = 1.0,
    chromiumrl_compositor: float = 1.0,
    chromiumrl_touch: float = 1.0,
    # Patch similarity (Meta SWE-RL)
    patch_similarity: float = 0.0,
    # Metadata
    issues: List[str] = None,
    weights: Dict[str, float] = None,
) -> MultiSignalReward:
    """
    Compute multi-signal reward with custom weights.

    Args:
        visual: SSIM visual similarity (0.0-1.0)
        dom_structure: DOM tree similarity (0.0-1.0)
        accessibility: Accessibility tree basic similarity (0.0-1.0)
        semantic_role_distribution: Role type distribution similarity (0.0-1.0)
        semantic_text_content: Text content similarity (0.0-1.0)
        semantic_interactive: Interactive element matching (0.0-1.0)
        semantic_landmarks: Landmark coverage (0.0-1.0)
        semantic_hierarchical: Hierarchical structure similarity (0.0-1.0)
        semantic_form_state: Form element state similarity (0.0-1.0)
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
        patch_similarity: Agent diff vs gold patch similarity (0.0-1.0)
        issues: List of human-readable issues
        weights: Custom weight dict (overrides defaults)

    Returns:
        MultiSignalReward with all scores and total
    """
    reward = MultiSignalReward(
        # Visual
        visual=visual,
        # Basic structural
        dom_structure=dom_structure,
        accessibility=accessibility,
        # Enhanced semantic
        semantic_role_distribution=semantic_role_distribution,
        semantic_text_content=semantic_text_content,
        semantic_interactive=semantic_interactive,
        semantic_landmarks=semantic_landmarks,
        semantic_hierarchical=semantic_hierarchical,
        semantic_form_state=semantic_form_state,
        # Error detection
        console_errors=console_errors,
        # Web Vitals
        cls=cls,
        lcp=lcp,
        inp=inp,
        # Layout
        layout_similarity=layout_similarity,
        # Performance
        performance=performance,
        # ChromiumRL
        chromiumrl_layout=chromiumrl_layout,
        chromiumrl_cls=chromiumrl_cls,
        chromiumrl_compositor=chromiumrl_compositor,
        chromiumrl_touch=chromiumrl_touch,
        # Patch similarity (Meta SWE-RL)
        patch_similarity=patch_similarity,
        # Metadata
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
