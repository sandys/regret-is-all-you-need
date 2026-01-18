"""
Multi-signal reward flattening for SkyRL integration.

Converts our 16-dimension multi-signal rewards (visual, semantic,
ChromiumRL, patch) into a scalar value for SkyRL training.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

# Default reward weights for flattening
DEFAULT_REWARD_WEIGHTS: Dict[str, float] = {
    # TEST-BASED REWARD (PRIMARY - ground truth)
    # is_resolved from FAIL_TO_PASS test verification
    "test_passed": 0.40,

    # Patch similarity (code correctness)
    "patch_similarity": 0.20,

    # Visual reward (screenshot SSIM)
    "visual": 0.10,

    # Semantic rewards (6 accessibility tree dimensions)
    "semantic_role_distribution": 0.015,
    "semantic_text_content": 0.015,
    "semantic_interactive": 0.015,
    "semantic_landmarks": 0.015,
    "semantic_hierarchical": 0.015,
    "semantic_form_state": 0.015,

    # ChromiumRL rewards (4 browser signals)
    "chromiumrl_layout": 0.02,
    "chromiumrl_cls": 0.02,
    "chromiumrl_compositor": 0.02,
    "chromiumrl_touch": 0.02,

    # Web Vitals
    "cls": 0.02,
    "lcp": 0.02,
    "inp": 0.02,
}


@dataclass
class RewardWeights:
    """
    Configurable reward weights for multi-signal flattening.

    Can be customized per training run to emphasize different signals.
    """

    weights: Dict[str, float] = field(default_factory=lambda: DEFAULT_REWARD_WEIGHTS.copy())

    def __post_init__(self):
        """Normalize weights to sum to 1.0."""
        total = sum(self.weights.values())
        if total > 0 and abs(total - 1.0) > 0.001:
            self.weights = {k: v / total for k, v in self.weights.items()}

    def get(self, key: str, default: float = 0.0) -> float:
        """Get weight for a signal."""
        return self.weights.get(key, default)

    @classmethod
    def from_dict(cls, config: Dict[str, float]) -> "RewardWeights":
        """Create from a configuration dictionary."""
        return cls(weights=config)

    @classmethod
    def emphasis_visual(cls) -> "RewardWeights":
        """Weights emphasizing visual correctness."""
        weights = DEFAULT_REWARD_WEIGHTS.copy()
        weights["visual"] = 0.40
        weights["patch_similarity"] = 0.10
        return cls(weights=weights)

    @classmethod
    def emphasis_patch(cls) -> "RewardWeights":
        """Weights emphasizing patch similarity."""
        weights = DEFAULT_REWARD_WEIGHTS.copy()
        weights["patch_similarity"] = 0.50
        weights["visual"] = 0.10
        return cls(weights=weights)

    @classmethod
    def patch_only(cls) -> "RewardWeights":
        """Weights using only patch similarity (like vanilla SkyRL)."""
        return cls(weights={"patch_similarity": 1.0})

    @classmethod
    def emphasis_test(cls) -> "RewardWeights":
        """Weights emphasizing test results (is_resolved) - PRIMARY for OpenHands."""
        return cls(weights={
            "test_passed": 0.40,
            "patch_similarity": 0.20,
            "visual": 0.10,
            "semantic_role_distribution": 0.015,
            "semantic_text_content": 0.015,
            "semantic_interactive": 0.015,
            "semantic_landmarks": 0.015,
            "semantic_hierarchical": 0.015,
            "semantic_form_state": 0.015,
            "chromiumrl_layout": 0.02,
            "chromiumrl_cls": 0.02,
            "chromiumrl_compositor": 0.02,
            "chromiumrl_touch": 0.02,
        })

    @classmethod
    def test_only(cls) -> "RewardWeights":
        """Weights using only test pass/fail (ground truth)."""
        return cls(weights={"test_passed": 1.0})


def flatten_reward(
    multi_signal: Dict[str, float],
    weights: Optional[RewardWeights] = None,
) -> float:
    """
    Flatten multi-signal reward to scalar for SkyRL.

    Args:
        multi_signal: Dictionary of reward signal values
        weights: Optional custom weights (uses DEFAULT_REWARD_WEIGHTS if None)

    Returns:
        Scalar reward value in [0, 1]
    """
    if weights is None:
        weights = RewardWeights()

    total = 0.0
    for signal, value in multi_signal.items():
        weight = weights.get(signal, 0.0)
        # Ensure value is in [0, 1]
        clamped_value = max(0.0, min(1.0, float(value)))
        total += weight * clamped_value

    return total


def extract_reward_components(info: Dict) -> Dict[str, float]:
    """
    Extract multi-signal reward components from environment info dict.

    Args:
        info: Info dictionary from environment step

    Returns:
        Dictionary of reward signal values
    """
    components = {}

    # Get multi_signal_reward if available
    multi_signal = info.get("multi_signal_reward", {})

    # TEST-BASED REWARD (PRIMARY - ground truth)
    # is_resolved from FAIL_TO_PASS test verification
    test_info = info.get("test_result", {})
    is_resolved = test_info.get("is_resolved", False)
    components["test_passed"] = 1.0 if is_resolved else 0.0

    # Visual
    components["visual"] = multi_signal.get("visual", 0.0)

    # Semantic signals
    components["semantic_role_distribution"] = multi_signal.get("semantic_role_distribution", 0.0)
    components["semantic_text_content"] = multi_signal.get("semantic_text_content", 0.0)
    components["semantic_interactive"] = multi_signal.get("semantic_interactive", 0.0)
    components["semantic_landmarks"] = multi_signal.get("semantic_landmarks", 0.0)
    components["semantic_hierarchical"] = multi_signal.get("semantic_hierarchical", 0.0)
    components["semantic_form_state"] = multi_signal.get("semantic_form_state", 0.0)

    # ChromiumRL signals
    chromiumrl = info.get("chromiumrl_reward", {})
    components["chromiumrl_layout"] = chromiumrl.get("layout_timing", 0.0)
    components["chromiumrl_cls"] = chromiumrl.get("cls_attribution", 0.0)
    components["chromiumrl_compositor"] = chromiumrl.get("compositor", 0.0)
    components["chromiumrl_touch"] = chromiumrl.get("touch_fidelity", 0.0)

    # Patch similarity
    patch_info = info.get("patch_reward", {})
    components["patch_similarity"] = patch_info.get("similarity", 0.0)

    # Web Vitals
    components["cls"] = multi_signal.get("cls", 0.0)
    components["lcp"] = multi_signal.get("lcp", 0.0)
    components["inp"] = multi_signal.get("inp", 0.0)

    return components


def compute_skyrl_reward(
    info: Dict,
    weights: Optional[RewardWeights] = None,
) -> tuple[float, Dict[str, float]]:
    """
    Compute SkyRL-compatible scalar reward from environment info.

    Args:
        info: Info dictionary from environment step
        weights: Optional custom weights

    Returns:
        Tuple of (scalar_reward, component_breakdown)
    """
    components = extract_reward_components(info)
    scalar = flatten_reward(components, weights)
    return scalar, components
