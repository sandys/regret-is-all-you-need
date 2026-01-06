"""
Reward computation for SWE-RL.

Multi-signal reward system combining:
- Visual: SSIM screenshot similarity
- Structure: DOM tree comparison, Accessibility tree comparison
- Semantic: Enhanced multi-dimensional accessibility analysis (role distribution,
  text content, interactive elements, landmarks, hierarchical structure, form state)
- Errors: Console error/exception tracking
- Web Vitals: CLS, LCP, INP performance metrics
- Layout: DOMSnapshot-based layout comparison
- Performance: Runtime performance metrics
- ChromiumRL: WootzApp custom instrumentation signals
- Patch Similarity: Agent diff vs gold patch comparison (Meta SWE-RL)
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

# Enhanced semantic rewards (multi-dimensional accessibility analysis)
from .semantic_reward import (
    SemanticSignals,
    SemanticReward,
    extract_semantic_signals,
    compute_semantic_reward,
    capture_accessibility_tree as capture_semantic_tree,
    compute_accessibility_similarity_enhanced,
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

# ChromiumRL rewards (WootzApp custom CDP domain)
from .chromiumrl import (
    ChromiumRLNotAvailableError,
    ChromiumRLReward,
    verify_chromiumrl_available,
    enable_chromiumrl_tracing,
    disable_chromiumrl_tracing,
    start_chromiumrl_capture,
    stop_chromiumrl_capture,
    navigate_and_enable_chromiumrl,
    collect_touch_traces,
    collect_layout_timings,
    collect_cls_attribution,
    collect_compositor_layers,
    collect_all_chromiumrl_signals,
    capture_interaction,
    get_main_frame_id,
    compute_layout_timing_reward,
    compute_cls_attribution_reward,
    compute_compositor_reward,
    compute_touch_fidelity_reward,
    compute_chromiumrl_reward,
    get_chromiumrl_issues,
)

# Patch similarity rewards (Meta SWE-RL)
from .patch_similarity import (
    PatchSimilarityReward,
    compute_patch_similarity,
    compute_file_overlap,
    get_patch_issues,
)

# Test verification rewards (SWE-bench Verified FAIL_TO_PASS tests)
from .test_verification import (
    TestResult,
    run_verification_tests,
    parse_test_list,
    build_django_test_command,
    build_pytest_command,
    convert_to_pytest_format,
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
    # Semantic (enhanced accessibility)
    "SemanticSignals",
    "SemanticReward",
    "extract_semantic_signals",
    "compute_semantic_reward",
    "capture_semantic_tree",
    "compute_accessibility_similarity_enhanced",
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
    # ChromiumRL
    "ChromiumRLNotAvailableError",
    "ChromiumRLReward",
    "verify_chromiumrl_available",
    "enable_chromiumrl_tracing",
    "disable_chromiumrl_tracing",
    "start_chromiumrl_capture",
    "stop_chromiumrl_capture",
    "navigate_and_enable_chromiumrl",
    "collect_touch_traces",
    "collect_layout_timings",
    "collect_cls_attribution",
    "collect_compositor_layers",
    "collect_all_chromiumrl_signals",
    "capture_interaction",
    "get_main_frame_id",
    "compute_layout_timing_reward",
    "compute_cls_attribution_reward",
    "compute_compositor_reward",
    "compute_touch_fidelity_reward",
    "compute_chromiumrl_reward",
    "get_chromiumrl_issues",
    # Patch similarity (Meta SWE-RL)
    "PatchSimilarityReward",
    "compute_patch_similarity",
    "compute_file_overlap",
    "get_patch_issues",
    # Test verification (SWE-bench FAIL_TO_PASS)
    "TestResult",
    "run_verification_tests",
    "parse_test_list",
    "build_django_test_command",
    "build_pytest_command",
    "convert_to_pytest_format",
]
