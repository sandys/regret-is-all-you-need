"""
Reward computation for SWE-RL.

Multi-signal reward system combining:
- Visual: SSIM screenshot similarity
- Structure: DOM tree comparison, Accessibility tree comparison
- Errors: Console error/exception tracking
- Web Vitals: CLS, LCP, INP performance metrics
- Layout: DOMSnapshot-based layout comparison
- Performance: Runtime performance metrics
"""

# Visual rewards
from .visual import compute_screenshot_similarity, compute_pixel_diff

# Structural rewards
from .dom import compute_dom_similarity, compute_dom_element_diff, capture_dom_tree
from .accessibility import (
    compute_accessibility_similarity,
    compute_accessibility_diff,
    capture_accessibility_tree,
)

# Error tracking
from .console import (
    ConsoleTracker,
    compute_console_reward,
    get_console_issues,
    setup_console_tracking,
)

# Web Vitals rewards
from .web_vitals import (
    compute_cls_reward,
    compute_lcp_reward,
    compute_inp_reward,
    compute_web_vitals_reward,
    get_vitals_issues,
    WebVitalsReward,
)

# Layout rewards
from .layout import (
    compute_layout_similarity,
    compute_layout_shift_score,
    compute_layout_reward,
    capture_dom_snapshot,
    LayoutReward,
)

# Performance rewards
from .performance import (
    PerformanceMetrics,
    PerformanceReward,
    compute_performance_reward,
    capture_performance_metrics,
    get_performance_issues,
)

# Composite rewards
from .composite import (
    composite_reward,
    success_threshold,
    compute_multi_signal_reward,
    multi_signal_success,
    MultiSignalReward,
)

__all__ = [
    # Visual
    "compute_screenshot_similarity",
    "compute_pixel_diff",
    # DOM
    "compute_dom_similarity",
    "compute_dom_element_diff",
    "capture_dom_tree",
    # Accessibility
    "compute_accessibility_similarity",
    "compute_accessibility_diff",
    "capture_accessibility_tree",
    # Console
    "ConsoleTracker",
    "compute_console_reward",
    "get_console_issues",
    "setup_console_tracking",
    # Web Vitals
    "compute_cls_reward",
    "compute_lcp_reward",
    "compute_inp_reward",
    "compute_web_vitals_reward",
    "get_vitals_issues",
    "WebVitalsReward",
    # Layout
    "compute_layout_similarity",
    "compute_layout_shift_score",
    "compute_layout_reward",
    "capture_dom_snapshot",
    "LayoutReward",
    # Performance
    "PerformanceMetrics",
    "PerformanceReward",
    "compute_performance_reward",
    "capture_performance_metrics",
    "get_performance_issues",
    # Composite
    "composite_reward",
    "success_threshold",
    "compute_multi_signal_reward",
    "multi_signal_success",
    "MultiSignalReward",
]
