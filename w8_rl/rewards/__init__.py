"""
Reward computation for SWE-RL / SkyRL.

Multi-signal reward system combining:
- Visual: SSIM screenshot similarity
- Semantic: Enhanced multi-dimensional accessibility analysis
- ChromiumRL: WootzApp custom instrumentation signals (layout, CLS, compositor, touch)
- Patch Similarity: Agent diff vs gold patch comparison (Meta SWE-RL)
"""

# Visual rewards
from .visual import (
    VisualRewardError,
    compute_screenshot_similarity,
    compute_pixel_diff,
)

# Enhanced semantic rewards (multi-dimensional accessibility analysis)
from .semantic_reward import (
    SemanticSignals,
    SemanticReward,
    SemanticRewardError,
    extract_semantic_signals,
    compute_semantic_reward,
    capture_accessibility_tree,
    compute_accessibility_similarity_enhanced,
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
    ChromiumRLSignalCollectionError,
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

# Ground truth metrics (Design2Code)
from .ground_truth import (
    GroundTruthError,
    GroundTruthMetrics,
    compute_ssim,
    compute_clip_similarity,
    compute_block_match,
    compute_text_match,
    compute_color_match,
    compute_ground_truth_metrics,
    compute_ground_truth_from_paths,
)

__all__ = [
    # Visual
    "VisualRewardError",
    "compute_screenshot_similarity",
    "compute_pixel_diff",
    # Semantic (enhanced accessibility)
    "SemanticSignals",
    "SemanticReward",
    "SemanticRewardError",
    "extract_semantic_signals",
    "compute_semantic_reward",
    "capture_accessibility_tree",
    "compute_accessibility_similarity_enhanced",
    # Composite
    "composite_reward",
    "success_threshold",
    "compute_multi_signal_reward",
    "multi_signal_success",
    "MultiSignalReward",
    # ChromiumRL
    "ChromiumRLNotAvailableError",
    "ChromiumRLSignalCollectionError",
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
    # Ground truth (Design2Code)
    "GroundTruthError",
    "GroundTruthMetrics",
    "compute_ssim",
    "compute_clip_similarity",
    "compute_block_match",
    "compute_text_match",
    "compute_color_match",
    "compute_ground_truth_metrics",
    "compute_ground_truth_from_paths",
]
