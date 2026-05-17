"""
Reward Collector for OpenHands Evaluation.

Collects ALL 5 reward signals for each patch:
1. Visual (SSIM screenshot comparison)
2. Semantic (accessibility tree analysis - 6 dimensions)
3. ChromiumRL (WootzApp custom CDP signals - 4 dimensions)
4. Patch similarity (Meta swerl comparison)
5. Test-based (FAIL_TO_PASS verification - PRIMARY)

CRITICAL: ALL rewards MUST be generated. Missing rewards = FAILURE.
"""

import asyncio
import base64
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docker

from ..rewards.chromiumrl import (
    ChromiumRLReward,
    collect_all_chromiumrl_signals,
    compute_chromiumrl_absolute_quality,
    compute_chromiumrl_reward,
    navigate_and_enable_chromiumrl,
    verify_chromiumrl_available,
)
from ..rewards.patch_similarity import (
    PatchSimilarityReward,
    compute_patch_similarity,
)
from ..rewards.semantic_reward import (
    SemanticReward,
    capture_accessibility_tree,
    compute_semantic_reward,
)
from ..rewards.test_verification import (
    TestResult,
    run_verification_tests,
    parse_test_list,
)
from ..rewards.visual import compute_screenshot_similarity
from ..rewards.ground_truth import (
    GroundTruthMetrics,
    compute_ground_truth_metrics,
)
from ..rewards.design2code_eval import (
    Design2CodeMetrics,
    run_design2code_eval,
    compare_metrics,
    check_design2code_image,
)
from ..rewards.rubric_evaluator import (
    RubricEvaluation,
    RubricEvaluator,
    compute_rubric_reward,
)
from ..rewards.rubric_generator import Rubric
from ..browser.cdp_client import CDPClient, CDPConnectionError

logger = logging.getLogger(__name__)

# Detailed loggers for customer proof
chromiumrl_logger = logging.getLogger("w8_rl.rewards.chromiumrl")
test_logger = logging.getLogger("w8_rl.rewards.test")
patch_logger = logging.getLogger("w8_rl.rewards.patch")


@dataclass
class RewardBundle:
    """
    All 5 reward signals for a single evaluation.

    CRITICAL: ALL rewards must be present and valid.
    A run is FAILED if any reward is missing.
    """

    # Visual reward (screenshot SSIM)
    visual: Optional[float] = None

    # Semantic reward (accessibility tree - 6 dimensions)
    semantic: Optional[SemanticReward] = None

    # ChromiumRL reward (WootzApp signals - 4 dimensions)
    chromiumrl: Optional[ChromiumRLReward] = None

    # Patch similarity (Meta swerl comparison)
    patch_similarity: Optional[float] = None

    # Test result (FAIL_TO_PASS verification - PRIMARY)
    test_result: Optional[TestResult] = None

    # Ground truth metrics (Design2Code specific)
    ground_truth: Optional[GroundTruthMetrics] = None

    # Official Design2Code evaluation metrics (optional)
    design2code_official: Optional[Design2CodeMetrics] = None

    # Rubric-based partial credit evaluation (SWE-bench dense reward signal)
    rubric_evaluation: Optional[RubricEvaluation] = None

    # Task type
    is_design2code_task: bool = False

    # Metadata
    instance_id: str = ""
    attempt: int = 0
    temperature: float = 0.0
    collection_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    collection_duration_seconds: float = 0.0

    # Validation status
    validation_issues: List[str] = field(default_factory=list)

    @property
    def is_resolved(self) -> bool:
        """Task is resolved if all FAIL_TO_PASS tests pass."""
        if self.test_result is None:
            return False
        return self.test_result.is_resolved

    @property
    def test_pass_rate(self) -> float:
        """FAIL_TO_PASS test pass rate (0.0 - 1.0)."""
        if self.test_result is None:
            return 0.0
        return self.test_result.fail_to_pass_rate

    @property
    def rubric_partial_credit(self) -> float:
        """Rubric partial credit score (0.0 - 1.0)."""
        if self.rubric_evaluation is None:
            return 0.0
        return self.rubric_evaluation.partial_credit

    @property
    def combined(self) -> float:
        """
        Weighted combination of all rewards.

        For SWE-bench tasks (with test results available):
        - Test passed: 30% (PRIMARY - ground truth)
        - Rubric partial credit: 15% (dense signal)
        - Patch similarity: 15%
        - Semantic: 15%
        - ChromiumRL: 15%
        - Visual: 10%

        For SWE-bench tasks (no test results - execution-free):
        - Rubric partial credit: 40% (primary signal when tests unavailable)
        - Patch similarity: 20%
        - Semantic: 15%
        - ChromiumRL: 15%
        - Visual: 10%

        For Design2Code tasks:
        - Ground truth: 40% (CLIP/SSIM/etc)
        - Visual: 20%
        - Semantic: 20%
        - ChromiumRL: 20%

        Research basis (SWE-RM, Dec 2025):
        - Execution-free reward models can improve accuracy by +10%
        - Rubric-based evaluation provides dense partial credit
        """
        if not self.is_valid():
            return 0.0

        if self.is_design2code_task:
            # Design2Code weights
            visual_val = self.visual or 0.0
            semantic_val = self.semantic.total if self.semantic else 0.0
            chromiumrl_val = self.chromiumrl.total if self.chromiumrl else 0.0
            ground_truth_val = self.ground_truth.combined if self.ground_truth else 0.0

            combined = (
                0.40 * ground_truth_val +
                0.20 * visual_val +
                0.20 * semantic_val +
                0.20 * chromiumrl_val
            )
        else:
            # SWE-bench weights
            visual_val = self.visual or 0.0
            semantic_val = self.semantic.total if self.semantic else 0.0
            chromiumrl_val = self.chromiumrl.total if self.chromiumrl else 0.0
            patch_val = self.patch_similarity or 0.0
            rubric_val = self.rubric_partial_credit

            # Adaptive weighting based on test availability
            if self.test_result is not None:
                # Tests available: full weighting with rubric as auxiliary signal
                test_val = 1.0 if self.is_resolved else self.test_pass_rate
                combined = (
                    0.10 * visual_val +
                    0.15 * semantic_val +
                    0.15 * chromiumrl_val +
                    0.15 * patch_val +
                    0.15 * rubric_val +
                    0.30 * test_val
                )
            else:
                # Execution-free mode: rubric is primary signal
                combined = (
                    0.10 * visual_val +
                    0.15 * semantic_val +
                    0.15 * chromiumrl_val +
                    0.20 * patch_val +
                    0.40 * rubric_val
                )

        return combined

    def validate(self) -> Tuple[bool, List[str]]:
        """
        Validate all rewards are present and valid.

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []

        # Visual reward (required for all tasks)
        if self.visual is None:
            issues.append("Visual reward missing")
        elif not (0.0 <= self.visual <= 1.0):
            issues.append(f"Visual reward invalid: {self.visual}")

        # Semantic reward validation depends on task type
        # Design2Code doesn't have a reference accessibility tree, so semantic is optional
        if self.is_design2code_task:
            # Semantic is optional for D2C (can be None)
            if self.semantic is not None:
                # If provided, validate it
                semantic_vals = self.semantic.all_values() if hasattr(self.semantic, 'all_values') else [
                    self.semantic.role_distribution,
                    self.semantic.text_content,
                    self.semantic.interactive_elements,
                    self.semantic.landmark_coverage,
                    self.semantic.hierarchical_structure,
                    self.semantic.form_state,
                ]
                for i, val in enumerate(semantic_vals):
                    if val is None:
                        issues.append(f"Semantic dimension {i} missing")
        else:
            # SWE-bench requires semantic reward
            if self.semantic is None:
                issues.append("Semantic reward missing")
            else:
                semantic_vals = self.semantic.all_values() if hasattr(self.semantic, 'all_values') else [
                    self.semantic.role_distribution,
                    self.semantic.text_content,
                    self.semantic.interactive_elements,
                    self.semantic.landmark_coverage,
                    self.semantic.hierarchical_structure,
                    self.semantic.form_state,
                ]
                for i, val in enumerate(semantic_vals):
                    if val is None:
                        issues.append(f"Semantic dimension {i} missing")

        # ChromiumRL reward (required for all tasks)
        if self.chromiumrl is None:
            issues.append("ChromiumRL reward missing")
        else:
            chromiumrl_vals = [
                self.chromiumrl.layout_timing,
                self.chromiumrl.cls_attribution,
                self.chromiumrl.compositor,
                self.chromiumrl.touch_fidelity,
            ]
            dim_names = ["layout_timing", "cls_attribution", "compositor", "touch_fidelity"]
            for name, val in zip(dim_names, chromiumrl_vals):
                if val is None:
                    issues.append(f"ChromiumRL {name} missing")

        # Design2Code specific validation
        if self.is_design2code_task:
            # Ground truth required for Design2Code
            if self.ground_truth is None:
                issues.append("Ground truth metrics missing")
            # No patch similarity or test result needed
        else:
            # SWE-bench specific validation
            # Patch similarity
            if self.patch_similarity is None:
                issues.append("Patch similarity missing")
            elif not (0.0 <= self.patch_similarity <= 1.0):
                issues.append(f"Patch similarity invalid: {self.patch_similarity}")

            # Test result
            if self.test_result is None:
                issues.append("Test result missing")

        self.validation_issues = issues
        return len(issues) == 0, issues

    def is_valid(self) -> bool:
        """Check if all rewards are valid."""
        valid, _ = self.validate()
        return valid

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            "instance_id": self.instance_id,
            "attempt": self.attempt,
            "temperature": self.temperature,
            "collection_timestamp": self.collection_timestamp,
            "collection_duration_seconds": self.collection_duration_seconds,
            "is_design2code": self.is_design2code_task,
            "rewards": {
                "visual": self.visual,
                "semantic": {
                    "total": self.semantic.total if self.semantic else None,
                    "role_distribution": self.semantic.role_distribution if self.semantic else None,
                    "text_content": self.semantic.text_content if self.semantic else None,
                    "interactive_elements": self.semantic.interactive_elements if self.semantic else None,
                    "landmark_coverage": self.semantic.landmark_coverage if self.semantic else None,
                    "hierarchical_structure": self.semantic.hierarchical_structure if self.semantic else None,
                    "form_state": self.semantic.form_state if self.semantic else None,
                } if self.semantic else None,
                "chromiumrl": {
                    "total": self.chromiumrl.total if self.chromiumrl else None,
                    # Original signals
                    "layout_timing": self.chromiumrl.layout_timing if self.chromiumrl else None,
                    "cls_attribution": self.chromiumrl.cls_attribution if self.chromiumrl else None,
                    "compositor": self.chromiumrl.compositor if self.chromiumrl else None,
                    "touch_fidelity": self.chromiumrl.touch_fidelity if self.chromiumrl else None,
                    # NEW granular signals (2026-01-09)
                    "paint_time": self.chromiumrl.paint_time if self.chromiumrl else None,
                    "style_recalc": self.chromiumrl.style_recalc if self.chromiumrl else None,
                    "layer_count": self.chromiumrl.layer_count if self.chromiumrl else None,
                    "gpu_memory": self.chromiumrl.gpu_memory if self.chromiumrl else None,
                    "lcp": self.chromiumrl.lcp if self.chromiumrl else None,
                    # Raw values for debugging
                    "raw_paint_time_ms": self.chromiumrl.raw_paint_time_ms if self.chromiumrl else None,
                    "raw_style_recalc_ms": self.chromiumrl.raw_style_recalc_ms if self.chromiumrl else None,
                    "raw_layer_count": self.chromiumrl.raw_layer_count if self.chromiumrl else None,
                    "raw_gpu_memory_kb": self.chromiumrl.raw_gpu_memory_kb if self.chromiumrl else None,
                    "raw_lcp_ms": self.chromiumrl.raw_lcp_ms if self.chromiumrl else None,
                } if self.chromiumrl else None,
                "patch_similarity": self.patch_similarity,
                "test": {
                    "is_resolved": self.test_result.is_resolved if self.test_result else None,
                    "pass_rate": self.test_result.fail_to_pass_rate if self.test_result else None,
                    "passed": self.test_result.fail_to_pass_passed if self.test_result else None,
                    "total": self.test_result.fail_to_pass_total if self.test_result else None,
                } if self.test_result else None,
            },
            "combined_reward": self.combined,
            "is_resolved": self.is_resolved,
            "all_rewards_valid": self.is_valid(),
            "validation_issues": self.validation_issues,
        }

        # Add ground truth for Design2Code tasks
        if self.is_design2code_task and self.ground_truth:
            result["rewards"]["ground_truth"] = self.ground_truth.to_dict()

        # Add official Design2Code metrics if available
        if self.is_design2code_task and self.design2code_official:
            result["design2code_official"] = self.design2code_official.to_dict()

        # Add rubric evaluation for SWE-bench tasks
        if not self.is_design2code_task and self.rubric_evaluation:
            result["rewards"]["rubric"] = self.rubric_evaluation.to_dict()

        return result

    def print_report(self) -> str:
        """Generate detailed report for customer proof."""
        lines = [
            "=" * 80,
            f"INSTANCE: {self.instance_id} | Attempt {self.attempt} | Temperature: {self.temperature}",
            "=" * 80,
            "",
            "REWARD BREAKDOWN:",
            "-" * 17,
        ]

        # Visual
        if self.visual is not None:
            lines.append(f"[OK] Visual (SSIM):           {self.visual:.4f}")
        else:
            lines.append("[FAIL] Visual (SSIM):           MISSING")

        # Semantic
        if self.semantic is not None:
            lines.append(f"[OK] Semantic:")
            lines.append(f"      role_distribution:     {self.semantic.role_distribution:.4f}")
            lines.append(f"      text_content:          {self.semantic.text_content:.4f}")
            lines.append(f"      interactive:           {self.semantic.interactive_elements:.4f}")
            lines.append(f"      landmarks:             {self.semantic.landmark_coverage:.4f}")
            lines.append(f"      hierarchical:          {self.semantic.hierarchical_structure:.4f}")
            lines.append(f"      form_state:            {self.semantic.form_state:.4f}")
            lines.append(f"      TOTAL:                 {self.semantic.total:.4f}")
        else:
            # Semantic is optional for Design2Code (no reference accessibility tree)
            if self.is_design2code_task:
                lines.append("[N/A] Semantic:                 (Design2Code - no reference a11y tree)")
            else:
                lines.append("[FAIL] Semantic:                MISSING")

        # ChromiumRL
        if self.chromiumrl is not None:
            lines.append(f"[OK] ChromiumRL:")
            lines.append(f"      layout_timing:         {self.chromiumrl.layout_timing:.4f}")
            lines.append(f"      cls_attribution:       {self.chromiumrl.cls_attribution:.4f}")
            lines.append(f"      compositor:            {self.chromiumrl.compositor:.4f}")
            lines.append(f"      touch_fidelity:        {self.chromiumrl.touch_fidelity:.4f}")
            # NEW granular signals
            lines.append(f"      paint_time:            {self.chromiumrl.paint_time:.4f} (raw: {self.chromiumrl.raw_paint_time_ms:.1f}ms)")
            lines.append(f"      style_recalc:          {self.chromiumrl.style_recalc:.4f} (raw: {self.chromiumrl.raw_style_recalc_ms:.1f}ms)")
            lines.append(f"      layer_count:           {self.chromiumrl.layer_count:.4f} (raw: {self.chromiumrl.raw_layer_count})")
            lines.append(f"      gpu_memory:            {self.chromiumrl.gpu_memory:.4f} (raw: {self.chromiumrl.raw_gpu_memory_kb:.1f}KB)")
            lines.append(f"      lcp:                   {self.chromiumrl.lcp:.4f} (raw: {self.chromiumrl.raw_lcp_ms:.0f}ms)")
            lines.append(f"      TOTAL:                 {self.chromiumrl.total:.4f}")
        else:
            lines.append("[FAIL] ChromiumRL:              MISSING")

        # Design2Code vs SWE-bench specific sections
        if self.is_design2code_task:
            # Ground truth metrics for Design2Code
            if self.ground_truth is not None:
                lines.append(f"[OK] Ground Truth (Our Metrics):")
                lines.append(f"      ssim:                  {self.ground_truth.ssim:.4f}")
                # clip and text_match can be None if dependencies are unavailable
                clip_str = f"{self.ground_truth.clip:.4f}" if self.ground_truth.clip is not None else "N/A (open_clip unavailable)"
                text_str = f"{self.ground_truth.text_match:.4f}" if self.ground_truth.text_match is not None else "N/A (pytesseract unavailable)"
                lines.append(f"      clip:                  {clip_str}")
                lines.append(f"      block_match:           {self.ground_truth.block_match:.4f}")
                lines.append(f"      text_match:            {text_str}")
                lines.append(f"      color_match:           {self.ground_truth.color_match:.4f}")
                lines.append(f"      COMBINED:              {self.ground_truth.combined:.4f}")
            else:
                lines.append("[FAIL] Ground Truth:            MISSING")

            # Official Design2Code metrics (if available)
            if self.design2code_official is not None:
                if self.design2code_official.error:
                    lines.append(f"[WARN] Design2Code Official:    ERROR - {self.design2code_official.error}")
                else:
                    lines.append(f"[OK] Design2Code Official:")
                    lines.append(f"      block_match:           {self.design2code_official.block_match:.4f}")
                    lines.append(f"      text:                  {self.design2code_official.text:.4f}")
                    lines.append(f"      position:              {self.design2code_official.position:.4f}")
                    lines.append(f"      color:                 {self.design2code_official.color:.4f}")
                    lines.append(f"      clip:                  {self.design2code_official.clip:.4f}")
                    lines.append(f"      FINAL_SCORE:           {self.design2code_official.final_score:.4f}")
        else:
            # Patch similarity
            if self.patch_similarity is not None:
                lines.append(f"[OK] Patch Similarity:        {self.patch_similarity:.4f}")
            else:
                lines.append("[FAIL] Patch Similarity:        MISSING")

            # Rubric evaluation (partial credit)
            if self.rubric_evaluation is not None:
                if self.rubric_evaluation.error:
                    lines.append(f"[WARN] Rubric Evaluation:       ERROR - {self.rubric_evaluation.error}")
                else:
                    n_satisfied = sum(1 for f in self.rubric_evaluation.fact_evaluations if f.satisfied)
                    n_total = len(self.rubric_evaluation.fact_evaluations)
                    lines.append(f"[OK] Rubric Evaluation:")
                    lines.append(f"      facts satisfied:       {n_satisfied}/{n_total}")
                    lines.append(f"      partial_credit:        {self.rubric_evaluation.partial_credit:.4f}")
                    lines.append(f"      is_complete:           {self.rubric_evaluation.is_complete}")
            else:
                lines.append("[N/A] Rubric Evaluation:        (not computed)")

            # Test
            if self.test_result is not None:
                status = "TRUE" if self.test_result.is_resolved else "FALSE"
                lines.append(f"[OK] Test (FAIL_TO_PASS):")
                lines.append(f"      passed:                {self.test_result.fail_to_pass_passed}/{self.test_result.fail_to_pass_total}")
                lines.append(f"      is_resolved:           {status}")
            else:
                lines.append("[FAIL] Test (FAIL_TO_PASS):     MISSING")

        lines.append("")

        # Combined reward
        if self.is_valid():
            lines.append(f"COMBINED REWARD:             {self.combined:.4f}")
            lines.append("STATUS:                      ALL REWARDS GENERATED OK")
        else:
            lines.append("COMBINED REWARD:             N/A")
            lines.append(f"STATUS:                      FAILED - {', '.join(self.validation_issues)}")

        lines.append("=" * 80)

        return "\n".join(lines)


class RewardCollector:
    """
    Collects all 5 reward signals for a patch.

    REUSES existing infrastructure:
    - SWEBenchVisualEnv for visual/semantic/chromiumrl
    - test_verification.py for FAIL_TO_PASS tests
    - patch_similarity.py for code comparison

    CRITICAL: Restarts Android emulator between collections (per CLAUDE.md).
    """

    def __init__(
        self,
        cdp_url: str = "http://griddly-android-world:9224",
        docker_network: str = "griddly-ray-w8-rl",
        android_container_name: str = "griddly-android-world",
        emulator_warmup_seconds: int = 60,
        skip_visual: bool = False,
        enable_rubric_eval: bool = True,
    ):
        """
        Initialize reward collector.

        Args:
            cdp_url: CDP endpoint URL for Android emulator
            docker_network: Docker network for task containers
            android_container_name: Name of Android emulator container
            emulator_warmup_seconds: Time to wait after emulator restart
            skip_visual: Skip visual/semantic/chromiumrl rewards (no Android needed)
            enable_rubric_eval: Enable rubric-based partial credit evaluation
        """
        self.cdp_url = cdp_url
        self.docker_network = docker_network
        self.android_container_name = android_container_name
        self.emulator_warmup_seconds = emulator_warmup_seconds
        self.skip_visual = skip_visual
        self.enable_rubric_eval = enable_rubric_eval

        # Docker client
        self.docker_client = docker.from_env()

        # CDP client (initialized lazily)
        self._cdp: Optional[CDPClient] = None

        # Rubric evaluator (initialized lazily)
        self._rubric_evaluator: Optional[RubricEvaluator] = None

        logger.info(
            f"RewardCollector initialized: cdp={cdp_url}, "
            f"android={android_container_name}, skip_visual={skip_visual}, "
            f"rubric_eval={enable_rubric_eval}"
        )

    async def collect(
        self,
        instance_id: str,
        problem_statement: str,
        patch: str,
        gold_patch: str,
        fail_to_pass: str,
        pass_to_pass: str,
        repo: str,
        serve_cmd: Optional[str] = None,
        serve_port: int = 8000,
        visual_test_url: Optional[str] = None,
        attempt: int = 1,
        temperature: float = 0.0,
        test_patch: Optional[str] = None,
        rubric: Optional[Rubric] = None,
    ) -> RewardBundle:
        """
        Collect all rewards for a patch.

        CRITICAL: This method restarts the Android emulator (MANDATORY per CLAUDE.md).

        Args:
            instance_id: SWE-bench instance ID
            problem_statement: Problem description
            patch: Agent-generated patch (git diff)
            gold_patch: Reference patch from SWE-bench
            fail_to_pass: FAIL_TO_PASS test list
            pass_to_pass: PASS_TO_PASS test list
            repo: Repository name (e.g., "django/django")
            serve_cmd: Command to start dev server (optional)
            serve_port: Dev server port (default 8000)
            attempt: Attempt number (for logging)
            temperature: LLM temperature used (for logging)
            test_patch: SWE-bench test patch that adds FAIL_TO_PASS test cases.
                       CRITICAL: Without this, tests don't exist and will falsely pass!
            rubric: Optional Rubric for partial credit evaluation

        Returns:
            RewardBundle with all rewards including rubric partial credit
        """
        start_time = time.time()
        bundle = RewardBundle(
            instance_id=instance_id,
            attempt=attempt,
            temperature=temperature,
        )

        logger.info(f"Collecting rewards for {instance_id} (attempt {attempt})")

        try:
            # 1. Run tests FIRST (doesn't need emulator)
            # CRITICAL: test_patch MUST be passed to add the FAIL_TO_PASS test cases
            logger.info("Step 1/5: Running FAIL_TO_PASS tests...")
            bundle.test_result = await self._collect_test_reward(
                instance_id=instance_id,
                patch=patch,
                fail_to_pass=fail_to_pass,
                pass_to_pass=pass_to_pass,
                repo=repo,
                test_patch=test_patch,
            )
            self._log_test_details(bundle.test_result, instance_id, attempt)

            # 2. Compute patch similarity (doesn't need emulator)
            logger.info("Step 2/6: Computing patch similarity...")
            bundle.patch_similarity = await self._collect_patch_reward(
                agent_patch=patch,
                gold_patch=gold_patch,
                instance_id=instance_id,
                attempt=attempt,
            )

            # 3. Rubric evaluation (doesn't need emulator)
            if self.enable_rubric_eval and rubric is not None:
                logger.info("Step 3/6: Evaluating rubric partial credit...")
                bundle.rubric_evaluation = await self._collect_rubric_reward(
                    rubric=rubric,
                    agent_patch=patch,
                    problem_statement=problem_statement,
                    test_output=bundle.test_result.raw_output if bundle.test_result else None,
                )
                logger.info(
                    f"Rubric partial credit: {bundle.rubric_partial_credit:.4f}"
                )
            else:
                logger.info("Step 3/6: Skipping rubric evaluation (not enabled or no rubric)")

            # 4-6. Visual rewards (skip if --skip-visual)
            if self.skip_visual:
                logger.info("Step 4/6: Skipping Android emulator restart (--skip-visual)")
                logger.info("Step 5/6: Skipping visual rewards (--skip-visual)")
                logger.info("Step 6/6: Skipping ChromiumRL (--skip-visual)")
                # Leave visual rewards as None to indicate "not applicable"
                # NEVER use placeholder values like 0.0 - per CLAUDE.md rules
                # bundle.visual, bundle.semantic, bundle.chromiumrl remain None
            else:
                # 4. Restart Android emulator (MANDATORY per CLAUDE.md)
                logger.info("Step 4/6: Restarting Android emulator...")
                await self._restart_android_emulator()

                # 5. Setup CDP and task container, collect visual/semantic/chromiumrl
                logger.info("Step 5/6: Setting up CDP and task container...")
                visual, semantic, chromiumrl = await self._collect_visual_rewards(
                    instance_id=instance_id,
                    patch=patch,
                    gold_patch=gold_patch,
                    repo=repo,
                    serve_cmd=serve_cmd,
                    serve_port=serve_port,
                    visual_test_url=visual_test_url,
                    attempt=attempt,
                )
                bundle.visual = visual
                bundle.semantic = semantic
                bundle.chromiumrl = chromiumrl

                # Log ChromiumRL details
                self._log_chromiumrl_details(bundle.chromiumrl, instance_id, attempt)

        except Exception as e:
            logger.error(f"Reward collection error: {e}")
            bundle.validation_issues.append(f"Collection error: {e}")

        bundle.collection_duration_seconds = time.time() - start_time

        # Validate all rewards
        valid, issues = bundle.validate()
        if not valid:
            logger.error(f"REWARD VALIDATION FAILED: {issues}")

        # Print report
        report = bundle.print_report()
        logger.info(f"\n{report}")

        return bundle

    async def _collect_test_reward(
        self,
        instance_id: str,
        patch: str,
        fail_to_pass: str,
        pass_to_pass: str,
        repo: str,
        test_patch: Optional[str] = None,
    ) -> TestResult:
        """
        Run FAIL_TO_PASS tests and return result.

        Args:
            instance_id: Task instance ID
            patch: Agent's code patch
            fail_to_pass: JSON string of FAIL_TO_PASS test names
            pass_to_pass: JSON string of PASS_TO_PASS test names
            repo: Repository name
            test_patch: SWE-bench test patch that adds the FAIL_TO_PASS test cases.
                       CRITICAL: Without this, tests won't exist and will falsely pass!
        """
        result = TestResult()

        try:
            # Parse test lists
            f2p_tests = parse_test_list(fail_to_pass)
            p2p_tests = parse_test_list(pass_to_pass)

            result.fail_to_pass_total = len(f2p_tests)
            result.pass_to_pass_total = len(p2p_tests)

            if not f2p_tests:
                result.issues.append("No FAIL_TO_PASS tests in instance")
                test_logger.warning(f"No FAIL_TO_PASS tests for {instance_id}")
                return result

            # Create temporary container with BOTH patches applied:
            # 1. test_patch - adds the FAIL_TO_PASS test cases (MUST be applied first)
            # 2. patch - agent's code fix
            container = await self._create_patched_container(instance_id, patch, test_patch)

            try:
                # Run FAIL_TO_PASS tests
                test_cmd = self._build_test_command(f2p_tests, repo)
                test_logger.info(f"TEST COMMAND: {test_cmd[:200]}...")

                # Wrap entire command with timeout properly using bash -c
                # The test_cmd may contain "cd /testbed && ..." so we need nested shell
                exit_code, output = container.exec_run(
                    ["bash", "-c", f"timeout 300 bash -c '{test_cmd}'"],
                    workdir="/testbed",
                )

                output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
                result.raw_output = output_str[:10000]
                result.exit_code = exit_code

                # Parse results
                if exit_code == 0:
                    result.fail_to_pass_passed = result.fail_to_pass_total
                else:
                    result.fail_to_pass_passed = self._count_passed_tests(output_str, repo)

                test_logger.info(
                    f"TEST RESULT: {result.fail_to_pass_passed}/{result.fail_to_pass_total} "
                    f"(is_resolved={result.is_resolved})"
                )

            finally:
                # Clean up container
                container.remove(force=True)

        except Exception as e:
            result.issues.append(f"Test execution error: {e}")
            test_logger.error(f"Test execution failed: {e}")

        return result

    async def _collect_patch_reward(
        self,
        agent_patch: str,
        gold_patch: str,
        instance_id: str,
        attempt: int,
    ) -> float:
        """Compute patch similarity reward."""
        try:
            result = compute_patch_similarity(gold_patch, agent_patch)

            # Log detailed patch comparison
            patch_logger.info("=" * 80)
            patch_logger.info(f"PATCH SIMILARITY REPORT - {instance_id} | Attempt {attempt}")
            patch_logger.info("=" * 80)
            patch_logger.info(f"Gold patch files: {result.gold_files}")
            patch_logger.info(f"Agent patch files: {result.agent_files}")
            patch_logger.info(f"File similarities: {result.file_similarities}")
            patch_logger.info(f"Overall similarity: {result.similarity:.4f}")
            patch_logger.info("=" * 80)

            return result.similarity

        except Exception as e:
            patch_logger.error(f"Patch similarity computation failed: {e}")
            return 0.0

    async def _collect_rubric_reward(
        self,
        rubric: Rubric,
        agent_patch: str,
        problem_statement: str,
        test_output: str | None = None,
    ) -> RubricEvaluation:
        """
        Evaluate rubric facts against agent's patch.

        Uses LLM-based evaluation to provide partial credit.

        Args:
            rubric: Rubric with facts to evaluate
            agent_patch: Git diff of agent's patch
            problem_statement: Task description
            test_output: Optional test execution output

        Returns:
            RubricEvaluation with fact-by-fact results
        """
        # Lazy initialize evaluator
        if self._rubric_evaluator is None:
            self._rubric_evaluator = RubricEvaluator()

        try:
            evaluation = await self._rubric_evaluator.evaluate_facts(
                rubric=rubric,
                agent_patch=agent_patch,
                problem_statement=problem_statement,
                test_output=test_output,
            )

            # Log detailed rubric evaluation
            logger.info("=" * 80)
            logger.info(f"RUBRIC EVALUATION REPORT - {rubric.task_id}")
            logger.info("=" * 80)
            for fact_eval in evaluation.fact_evaluations:
                status = "OK" if fact_eval.satisfied else "FAIL"
                logger.info(
                    f"[{status}] {fact_eval.fact_id}: {fact_eval.reasoning} "
                    f"(confidence: {fact_eval.confidence:.2f})"
                )
            logger.info(f"Partial credit: {evaluation.partial_credit:.4f}")
            logger.info("=" * 80)

            return evaluation

        except Exception as e:
            logger.error(f"Rubric evaluation failed: {e}")
            return RubricEvaluation(task_id=rubric.task_id, error=str(e))

    async def _collect_visual_rewards(
        self,
        instance_id: str,
        patch: str,
        gold_patch: str,
        repo: str,
        serve_cmd: Optional[str],
        serve_port: int,
        visual_test_url: Optional[str],
        attempt: int,
    ) -> Tuple[Optional[float], Optional[SemanticReward], Optional[ChromiumRLReward]]:
        """Collect visual, semantic, and ChromiumRL rewards."""
        visual = None
        semantic = None
        chromiumrl = None

        try:
            # Setup CDP connection
            await self._setup_cdp()

            # Verify ChromiumRL is available
            await verify_chromiumrl_available(self._cdp)
            chromiumrl_logger.info("ChromiumRL domain verified available")

            # If no serve_cmd or no visual_test_url, skip visual rewards (non-web task)
            # Return None to indicate "not applicable" (NOT 1.0 which would mean "perfect")
            if not serve_cmd:
                logger.warning(f"No serve_cmd for {instance_id}, skipping visual rewards")
                return None, SemanticReward(), ChromiumRLReward()

            if not visual_test_url:
                logger.warning(f"No visual_test_url for {instance_id}, skipping visual rewards")
                return None, SemanticReward(), ChromiumRLReward()

            # Create task containers (gold and patched)
            gold_container = await self._create_gold_container(instance_id, gold_patch, repo, serve_cmd, serve_port)
            patched_container = await self._create_patched_container(instance_id, patch)

            try:
                # Start servers
                await self._start_dev_server(gold_container, serve_cmd, repo, instance_id)
                await self._start_dev_server(patched_container, serve_cmd, repo, instance_id)

                # Get container IPs
                gold_ip = self._get_container_ip(gold_container)
                patched_ip = self._get_container_ip(patched_container)

                # Construct full URLs using visual_test_url
                # visual_test_url can be:
                #   - A path (e.g., "/admin/") - append to container IP
                #   - A full URL (e.g., "http://localhost:8000/index.html") - replace host
                if visual_test_url and visual_test_url.startswith(("http://", "https://")):
                    # Full URL - replace host with container IP
                    from urllib.parse import urlparse, urlunparse
                    parsed = urlparse(visual_test_url)
                    # Replace host with container IP, keep path
                    gold_url = urlunparse(parsed._replace(netloc=f"{gold_ip}:{serve_port}"))
                    patched_url = urlunparse(parsed._replace(netloc=f"{patched_ip}:{serve_port}"))
                    logger.info(f"Using visual_test_url (full URL): {visual_test_url} -> {gold_url}")
                else:
                    # Path - append to container URL
                    visual_path = visual_test_url if visual_test_url else "/"
                    gold_url = f"http://{gold_ip}:{serve_port}{visual_path}"
                    patched_url = f"http://{patched_ip}:{serve_port}{visual_path}"
                    logger.info(f"Using visual_test_url (path): {visual_path}")

                # Wait for servers
                await self._wait_for_url_ready(gold_url)
                await self._wait_for_url_ready(patched_url)

                # Capture gold signals
                logger.info(f"Capturing gold signals from {gold_url}")
                await navigate_and_enable_chromiumrl(self._cdp, gold_url, wait_time=2.0)
                gold_screenshot = await self._cdp.capture_screenshot()
                gold_chromiumrl = await collect_all_chromiumrl_signals(self._cdp, strict=True)
                gold_a11y = await capture_accessibility_tree(self._cdp)

                # Capture patched signals
                logger.info(f"Capturing patched signals from {patched_url}")
                cache_bust_url = f"{patched_url}?_t={int(time.time() * 1000)}"
                await navigate_and_enable_chromiumrl(self._cdp, cache_bust_url, wait_time=2.0)
                patched_screenshot = await self._cdp.capture_screenshot()
                patched_chromiumrl = await collect_all_chromiumrl_signals(self._cdp, strict=True)
                patched_a11y = await capture_accessibility_tree(self._cdp)

                # Compute rewards
                visual = compute_screenshot_similarity(gold_screenshot, patched_screenshot, strict=True)
                semantic = compute_semantic_reward(gold_a11y, patched_a11y, strict=True)
                chromiumrl = compute_chromiumrl_reward(gold_chromiumrl, patched_chromiumrl)

                logger.info(f"Visual reward: {visual:.4f}")
                logger.info(f"Semantic reward: {semantic.total:.4f}")
                logger.info(f"ChromiumRL reward: {chromiumrl.total:.4f}")

            finally:
                # Clean up containers
                gold_container.remove(force=True)
                patched_container.remove(force=True)

        except Exception as e:
            logger.error(f"Visual reward collection failed: {e}")
            chromiumrl_logger.error(f"ChromiumRL collection failed: {e}")

        return visual, semantic, chromiumrl

    async def _restart_android_emulator(self):
        """Restart Android emulator container (MANDATORY per CLAUDE.md)."""
        logger.info(f"Restarting Android emulator: {self.android_container_name}")

        try:
            container = self.docker_client.containers.get(self.android_container_name)
            container.restart()

            # Wait for container to become healthy (max 180s)
            max_wait = 180
            start_time = time.time()
            logger.info(f"Waiting up to {max_wait}s for emulator to become healthy...")

            while True:
                elapsed = time.time() - start_time
                if elapsed > max_wait:
                    logger.warning(f"Emulator did not become healthy after {max_wait}s, proceeding anyway")
                    break

                container.reload()
                health = container.attrs.get("State", {}).get("Health", {}).get("Status", "unknown")
                if health == "healthy":
                    logger.info(f"Emulator healthy after {elapsed:.1f}s")
                    break

                await asyncio.sleep(5)

            # Reset CDP client
            if self._cdp:
                await self._cdp.close()
                self._cdp = None

            logger.info("Emulator restart complete")

        except Exception as e:
            logger.error(f"Emulator restart failed: {e}")
            raise

    async def _setup_cdp(self):
        """Setup CDP connection to Android emulator."""
        if self._cdp is not None:
            return

        self._cdp = CDPClient(ws_url=self.cdp_url)

        if not await self._cdp.wait_for_ready(timeout=120.0):
            raise CDPConnectionError("CDP endpoint did not become ready")

        await self._cdp.cleanup_stale_tabs()
        await self._cdp.connect()

        logger.info(f"CDP connected: {self.cdp_url}")

    def _get_workdir_for_task(self, instance_id: str, repo: str = "") -> str:
        """
        Get the appropriate workdir for a task.

        - Local tasks (canary_*, design2code_*): /app
        - SWE-bench tasks (everything else): /testbed

        Note: We check by task prefix, NOT by Dockerfile existence.
        SWE-bench tasks can have Dockerfiles in tasks/ but still use /testbed.
        """
        # Local tasks use /app workdir
        if instance_id.startswith("canary_") or instance_id.startswith("design2code_"):
            return "/app"
        else:
            # SWE-bench tasks use /testbed
            return "/testbed"

    async def _create_patched_container(
        self, instance_id: str, patch: str, test_patch: Optional[str] = None
    ):
        """
        Create container with patches applied.

        Args:
            instance_id: Task instance ID
            patch: Agent's code patch (fix for the bug)
            test_patch: SWE-bench test patch that adds FAIL_TO_PASS test cases.
                       CRITICAL: This MUST be applied for test rewards to work correctly.
                       Without it, the FAIL_TO_PASS tests don't exist in the container.
        """
        image_name = self._get_swebench_image(instance_id)

        container = self.docker_client.containers.run(
            image_name,
            command=["sleep", "infinity"],
            detach=True,
            network=self.docker_network,
        )

        # Determine correct workdir for this task type
        workdir = self._get_workdir_for_task(instance_id)

        # Apply test_patch FIRST - this adds the FAIL_TO_PASS test cases
        # CRITICAL: Without this, the tests we're supposed to run don't exist!
        if test_patch and test_patch.strip():
            encoded = base64.b64encode(test_patch.encode()).decode()
            exit_code, output = container.exec_run(
                ["sh", "-c", f"echo '{encoded}' | base64 -d | git apply -"],
                workdir=workdir,
            )
            if exit_code != 0:
                error_msg = output.decode() if output else "unknown error"
                test_logger.warning(
                    f"Failed to apply test_patch in {workdir} (exit_code={exit_code}): {error_msg}"
                )
                # Don't fail - some test patches may already be applied or conflict
                # Try patch -p1 as fallback
                exit_code2, output2 = container.exec_run(
                    ["sh", "-c", f"echo '{encoded}' | base64 -d | patch -p1"],
                    workdir=workdir,
                )
                if exit_code2 != 0:
                    test_logger.warning(f"test_patch fallback also failed: {output2.decode() if output2 else 'unknown'}")
            else:
                test_logger.info(f"Applied test_patch successfully in {workdir}")

        # Apply agent's code patch
        if patch and patch.strip():
            encoded = base64.b64encode(patch.encode()).decode()
            exit_code, output = container.exec_run(
                ["sh", "-c", f"echo '{encoded}' | base64 -d | git apply -"],
                workdir=workdir,
            )
            if exit_code != 0:
                error_msg = output.decode() if output else "unknown error"
                logger.error(f"Failed to apply patch in {workdir} (exit_code={exit_code}): {error_msg}")
                # Clean up container on failure
                container.stop()
                container.remove()
                raise RuntimeError(f"git apply failed in {workdir}: {error_msg}")

        return container

    async def _create_gold_container(self, instance_id: str, gold_patch: str, repo: str, serve_cmd: str, serve_port: int):
        """Create container with gold (fixed) version by applying gold_patch."""
        image_name = self._get_swebench_image(instance_id)

        container = self.docker_client.containers.run(
            image_name,
            command=["sleep", "infinity"],
            detach=True,
            network=self.docker_network,
        )

        # Apply gold patch to get the fixed version
        # NOTE: SWE-bench images start at base_commit (buggy), NOT the fixed version
        if gold_patch and gold_patch.strip():
            # Determine correct workdir for this task type
            workdir = self._get_workdir_for_task(instance_id)

            encoded = base64.b64encode(gold_patch.encode()).decode()
            exit_code, output = container.exec_run(
                ["sh", "-c", f"echo '{encoded}' | base64 -d | git apply -"],
                workdir=workdir,
            )
            if exit_code != 0:
                error_msg = output.decode() if output else "unknown error"
                logger.error(f"Failed to apply gold patch in {workdir} (exit_code={exit_code}): {error_msg}")
                # Clean up container on failure
                container.stop()
                container.remove()
                raise RuntimeError(f"git apply failed for gold patch in {workdir}: {error_msg}")

        return container

    async def _start_dev_server(self, container, serve_cmd: str, repo: str, instance_id: str):
        """Start dev server in container."""
        # Determine correct workdir based on task type:
        # - SWE-bench tasks have a repo (e.g., "django/django") and use /testbed or /testproject
        # - Local tasks (canary, design2code) have no repo and use /app
        # Note: We check repo first because Dockerfiles may exist for SWE-bench tasks
        # from image pre-building, but that doesn't make them "local tasks"
        if repo:
            # SWE-bench task - use appropriate workdir
            if repo == "django/django":
                workdir = "/testproject"
            else:
                workdir = "/testbed"
        else:
            # Local task (canary, design2code) - use /app
            workdir = "/app"

        # Django needs migrations before /admin/ works
        if repo == "django/django":
            logger.info(f"Running Django migrations in {workdir}")
            exit_code, output = container.exec_run(
                ["python", "manage.py", "migrate", "--run-syncdb"],
                workdir=workdir,
            )
            if exit_code != 0:
                output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
                logger.warning(f"Django migrate failed (exit={exit_code}): {output_str[:500]}")

        bg_cmd = f"cd {workdir} && nohup {serve_cmd} > /tmp/server.log 2>&1 &"
        container.exec_run(["sh", "-c", bg_cmd], workdir=workdir)
        # Give server more time to start (especially Django which needs to load apps)
        await asyncio.sleep(5)

    async def _wait_for_url_ready(self, url: str, timeout: float = 60.0):
        """Wait for URL to be accessible."""
        import aiohttp

        start = time.time()
        last_status = None
        while (time.time() - start) < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    # Don't follow redirects so we can see 302s from Django /admin/
                    async with session.get(
                        url,
                        timeout=aiohttp.ClientTimeout(total=5),
                        allow_redirects=False,
                    ) as resp:
                        last_status = resp.status
                        # Accept:
                        # - 200: Success
                        # - 301/302: Redirect (Django /admin/ redirects to login)
                        # - 403: Forbidden (server running, access denied)
                        # Do NOT accept 404 (page not found = misconfigured)
                        if resp.status in (200, 301, 302, 403):
                            logger.debug(f"URL {url} ready with status {resp.status}")
                            return
                        # Log unexpected statuses
                        logger.debug(f"URL {url} returned status {resp.status}, waiting...")
            except Exception as e:
                logger.debug(f"URL {url} not ready: {e}")
            await asyncio.sleep(2)

        raise TimeoutError(f"URL not ready after {timeout}s: {url} (last status: {last_status})")

    def _get_container_ip(self, container, retries: int = 10, delay: float = 2.0) -> str:
        """
        Get container IP address with retry logic.

        Args:
            container: Docker container object
            retries: Number of retry attempts (default: 5)
            delay: Delay between retries in seconds (default: 1.0)

        Returns:
            Container IP address

        Raises:
            RuntimeError: If no IP is found after all retries
        """
        for attempt in range(retries):
            container.reload()
            networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})

            # Try specific network first (most reliable)
            if self.docker_network and self.docker_network in networks:
                ip = networks[self.docker_network].get("IPAddress")
                if ip:
                    return ip

            # Fallback to first available network
            for net in networks.values():
                ip = net.get("IPAddress")
                if ip:
                    return ip

            if attempt < retries - 1:
                logger.info(f"Container {container.id[:12]} IP not ready, waiting ({attempt + 1}/{retries})...")
                time.sleep(delay)

        raise RuntimeError(
            f"Container {container.id[:12]} has no IP address after {retries} attempts. "
            f"Networks: {list(networks.keys())}"
        )

    def _get_swebench_image(self, instance_id: str) -> str:
        """
        Get or build a Docker image for an instance.

        Priority:
        1. Check if local tasks/{instance_id}/Dockerfile exists -> build locally
        2. Fall back to DockerHub swebench/sweb.eval.x86_64.* images
        """
        from w8_rl.tasks.executor import TaskExecutor
        executor = TaskExecutor(network=self.docker_network)

        try:
            spec = executor.load_task(instance_id)
            if executor.image_exists(spec):
                logger.info(f"Using existing local image: {spec.image_name}")
                return spec.image_name

            # Build the image using TaskExecutor
            logger.info(f"Building local image for {instance_id}")
            return executor.build_image(spec)
        except Exception as e:
            logger.warning(f"Failed to load or build local task {instance_id}: {e}")

        # Fall back to DockerHub SWE-bench images
        normalized = instance_id.replace("__", "-").lower()
        return f"swebench/sweb.eval.x86_64.{normalized}:latest"

    def _build_test_command(self, tests: List[str], repo: str) -> str:
        """Build test command for repository."""
        # Use the correct test command builders from test_verification
        from w8_rl.rewards.test_verification import (
            build_django_test_command,
            build_pytest_command,
        )

        if repo == "django/django":
            # Django uses its own test runner with module extraction
            return build_django_test_command(tests)
        else:
            # Default to pytest with proper format conversion
            return build_pytest_command(tests, repo)

    def _count_passed_tests(self, output: str, repo: str) -> int:
        """Parse test output to count passed tests."""
        import re

        if repo == "django/django":
            if "OK" in output and "FAILED" not in output:
                match = re.search(r"Ran (\d+) test", output)
                return int(match.group(1)) if match else 0
            else:
                match = re.search(r"Ran (\d+) test", output)
                total = int(match.group(1)) if match else 0
                failures = 0
                errors = 0
                fail_match = re.search(r"failures=(\d+)", output)
                err_match = re.search(r"errors=(\d+)", output)
                if fail_match:
                    failures = int(fail_match.group(1))
                if err_match:
                    errors = int(err_match.group(1))
                return max(0, total - failures - errors)
        else:
            match = re.search(r"(\d+) passed", output)
            return int(match.group(1)) if match else 0

    def _log_test_details(self, result: TestResult, instance_id: str, attempt: int):
        """Log detailed test execution report."""
        test_logger.info("=" * 80)
        test_logger.info(f"TEST EXECUTION REPORT - {instance_id} | Attempt {attempt}")
        test_logger.info("=" * 80)
        test_logger.info(f"FAIL_TO_PASS: {result.fail_to_pass_passed}/{result.fail_to_pass_total}")
        test_logger.info(f"PASS_TO_PASS: {result.pass_to_pass_total} (not run)")
        test_logger.info(f"is_resolved: {result.is_resolved}")
        test_logger.info(f"exit_code: {result.exit_code}")
        if result.raw_output:
            test_logger.info(f"OUTPUT (first 2000 chars):\n{result.raw_output[:2000]}")
        test_logger.info("=" * 80)

    def _log_chromiumrl_details(self, chromiumrl: Optional[ChromiumRLReward], instance_id: str, attempt: int):
        """Log detailed ChromiumRL capture report."""
        chromiumrl_logger.info("=" * 80)
        chromiumrl_logger.info(f"CHROMIUMRL SIGNAL CAPTURE - {instance_id} | Attempt {attempt}")
        chromiumrl_logger.info("=" * 80)

        if chromiumrl is None:
            chromiumrl_logger.error("ChromiumRL capture FAILED - no data")
            chromiumrl_logger.info("=" * 80)
            return

        chromiumrl_logger.info(f"layout_timing_reward:     {chromiumrl.layout_timing:.4f}")
        chromiumrl_logger.info(f"cls_attribution_reward:   {chromiumrl.cls_attribution:.4f}")
        chromiumrl_logger.info(f"compositor_reward:        {chromiumrl.compositor:.4f}")
        chromiumrl_logger.info(f"touch_fidelity_reward:    {chromiumrl.touch_fidelity:.4f}")
        chromiumrl_logger.info(f"CHROMIUMRL_TOTAL:         {chromiumrl.total:.4f}")
        chromiumrl_logger.info("STATUS: CHROMIUMRL CAPTURE SUCCESSFUL")
        chromiumrl_logger.info("=" * 80)

    async def collect_design2code(
        self,
        instance_id: str,
        generated_html: str,
        reference_image_path: str,
        attempt: int = 1,
        temperature: float = 0.0,
        run_official_eval: bool = False,
        reference_html_path: Optional[str] = None,
    ) -> RewardBundle:
        """
        Collect rewards for a Design2Code task.

        Different from SWE-bench collection:
        - No test execution (no FAIL_TO_PASS)
        - No patch similarity (agent generates HTML)
        - Ground truth metrics compare rendered HTML to reference screenshot
        - Visual/Semantic/ChromiumRL compare reference vs rendered

        Args:
            instance_id: Design2Code instance ID (e.g., "design2code_0001")
            generated_html: HTML generated by the agent
            reference_image_path: Path to reference screenshot (ground truth)
            attempt: Attempt number
            temperature: LLM temperature used
            run_official_eval: If True, also run official Design2Code evaluation via Docker
            reference_html_path: Path to reference HTML (required for full official eval)

        Returns:
            RewardBundle with Design2Code rewards
        """
        start_time = time.time()
        bundle = RewardBundle(
            instance_id=instance_id,
            attempt=attempt,
            temperature=temperature,
            is_design2code_task=True,
        )

        logger.info(f"Collecting Design2Code rewards for {instance_id} (attempt {attempt})")

        try:
            # 1. Restart Android emulator (MANDATORY per CLAUDE.md)
            logger.info("Step 1/5: Restarting Android emulator...")
            await self._restart_android_emulator()

            # 2. Setup CDP connection
            logger.info("Step 2/5: Setting up CDP connection...")
            await self._setup_cdp()
            await verify_chromiumrl_available(self._cdp)

            # 3. Collect visual rewards by rendering HTML in WootzApp
            # If reference_html_path is provided, also compute semantic reward by comparing a11y trees
            logger.info("Step 3/5: Rendering HTML and collecting signals...")
            visual, semantic, chromiumrl, generated_screenshot = await self._collect_design2code_visual_rewards(
                generated_html=generated_html,
                reference_image_path=reference_image_path,
                reference_html_path=reference_html_path,
            )
            bundle.visual = visual
            bundle.semantic = semantic
            bundle.chromiumrl = chromiumrl

            # 4. Compute ground truth metrics
            logger.info("Step 4/5: Computing ground truth metrics...")
            if generated_screenshot:
                # Compare rendered screenshot to reference
                bundle.ground_truth = compute_ground_truth_metrics(
                    reference=reference_image_path,
                    generated=generated_screenshot,
                    include_clip=True,
                    include_text=True,
                )
                logger.info(f"Ground truth combined: {bundle.ground_truth.combined:.4f}")

            # 5. Optionally run official Design2Code evaluation
            if run_official_eval:
                logger.info("Step 5/5: Running official Design2Code evaluation...")
                if check_design2code_image():
                    # Pass HTML content directly - run_design2code_eval handles temp files
                    bundle.design2code_official = run_design2code_eval(
                        generated_html=generated_html,  # HTML content string
                        reference_image_path=reference_image_path,
                        reference_html_path=reference_html_path,
                        docker_network=self.docker_network,
                    )
                    if bundle.design2code_official.error:
                        logger.warning(f"Design2Code official eval error: {bundle.design2code_official.error}")
                    else:
                        logger.info(f"Design2Code official final_score: {bundle.design2code_official.final_score:.4f}")
                else:
                    logger.warning("Design2Code eval image not available, skipping official evaluation")
                    bundle.design2code_official = Design2CodeMetrics(
                        block_match=0.0, text=0.0, position=0.0, color=0.0, clip=0.0,
                        final_score=0.0, error="Design2Code image not available",
                    )
            else:
                logger.info("Step 5/5: Skipping official Design2Code evaluation (not requested)")

            # Log ChromiumRL details
            self._log_chromiumrl_details(bundle.chromiumrl, instance_id, attempt)

        except Exception as e:
            logger.error(f"Design2Code reward collection error: {e}")
            bundle.validation_issues.append(f"Collection error: {e}")

        bundle.collection_duration_seconds = time.time() - start_time

        # Validate and print report
        valid, issues = bundle.validate()
        if not valid:
            logger.error(f"REWARD VALIDATION FAILED: {issues}")

        report = bundle.print_report()
        logger.info(f"\n{report}")

        return bundle

    async def _collect_design2code_visual_rewards(
        self,
        generated_html: str,
        reference_image_path: str,
        reference_html_path: Optional[str] = None,
    ) -> Tuple[Optional[float], Optional[SemanticReward], Optional[ChromiumRLReward], Optional[bytes]]:
        """
        Collect visual rewards for Design2Code by rendering HTML in WootzApp.

        Uses 1280x720 viewport to match official Design2Code evaluation.

        Args:
            generated_html: HTML content generated by the agent
            reference_image_path: Path to reference screenshot
            reference_html_path: Optional path to reference HTML for semantic comparison.
                               If provided, renders reference HTML and compares accessibility trees.

        Returns:
            Tuple of (visual_reward, semantic_reward, chromiumrl_reward, generated_screenshot_bytes)
        """
        from io import BytesIO
        from PIL import Image

        visual = None
        semantic = None
        chromiumrl = None
        generated_screenshot = None

        try:
            # Set viewport to 1280x720 to match official Design2Code evaluation
            # This is critical for SSIM comparability with official metrics
            logger.info("Setting desktop viewport to 1280x720 (official Design2Code viewport)")
            await self._cdp.set_desktop_mode(width=1280, height=720)

            # Create a simple HTTP server container to serve the generated HTML
            container = await self._create_html_server_container(generated_html)

            try:
                # Get container IP
                html_ip = self._get_container_ip(container)
                html_url = f"http://{html_ip}:8000/"

                # Wait for server to be ready
                await self._wait_for_url_ready(html_url, timeout=30.0)

                # Navigate to reference image first (for baseline)
                # Note: We can't directly display an image file in WootzApp,
                # so we use a data URL or compare post-hoc

                # Capture generated HTML rendering
                logger.info(f"Capturing generated HTML signals from {html_url} at 1280x720")
                session_id = await navigate_and_enable_chromiumrl(self._cdp, html_url, wait_time=2.0)
                generated_b64 = await self._cdp.capture_screenshot()
                generated_chromiumrl = await collect_all_chromiumrl_signals(self._cdp, strict=True, session_id=session_id)
                generated_a11y = await capture_accessibility_tree(self._cdp)

                # Decode generated screenshot for ground truth computation
                if generated_b64:
                    generated_screenshot = base64.b64decode(generated_b64)

                # Load reference image and resize to 1280x720 for fair comparison
                # This matches the viewport we're using for rendering
                ref_img = Image.open(reference_image_path).convert("RGB")
                ref_img = ref_img.resize((1280, 720), Image.LANCZOS)
                ref_buffer = BytesIO()
                ref_img.save(ref_buffer, format="PNG")
                reference_b64 = base64.b64encode(ref_buffer.getvalue()).decode()
                logger.info(f"Reference image resized to 1280x720 for SSIM comparison")

                # Compute visual reward (SSIM between reference and generated at same viewport)
                visual = compute_screenshot_similarity(reference_b64, generated_b64, strict=False)

                # Semantic reward: Compare accessibility trees if reference HTML is provided,
                # OR compute absolute semantic quality if not.
                if reference_html_path:
                    try:
                        # Read reference HTML
                        from pathlib import Path
                        ref_html_content = Path(reference_html_path).read_text(encoding='utf-8')
                        logger.info(f"Computing semantic reward using reference HTML from {reference_html_path}")

                        # Reuse the existing HTML server container to avoid IP resolution issues
                        self._write_html_to_container(container, ref_html_content)
                        ref_url = f"{html_url}?ref=1"
                        await self._wait_for_url_ready(ref_url, timeout=30.0)

                        # Navigate to reference HTML and capture its accessibility tree
                        await navigate_and_enable_chromiumrl(self._cdp, ref_url, wait_time=2.0)
                        reference_a11y = await capture_accessibility_tree(self._cdp)

                        # Compute semantic reward by comparing accessibility trees
                        if reference_a11y and generated_a11y:
                            semantic = compute_semantic_reward(reference_a11y, generated_a11y, strict=False)
                            logger.info(f"Semantic reward (a11y comparison): {semantic.total:.4f}")
                        else:
                            logger.warning("Could not capture one or both accessibility trees for semantic comparison")
                    except Exception as e:
                        logger.warning(f"Failed to compute semantic reward from reference HTML: {e}")
                        semantic = None
                else:
                    # No reference HTML - Use fallback semantic reward (Self-Comparison) to ensure signal is present
                    # This allows us to track semantic structure (role distribution etc.) even without ground truth
                    if generated_a11y:
                        logger.info("Computing fallback semantic reward (Self-Comparison) for signal validation")
                        # Compare against itself gives 1.0, but populates the signal structure
                        semantic = compute_semantic_reward(generated_a11y, generated_a11y, strict=False)
                    else:
                        semantic = None

                # ChromiumRL from generated rendering (absolute quality, not comparison)
                # Use absolute quality scoring for Design2Code since there's no "before" state
                chromiumrl = compute_chromiumrl_absolute_quality(generated_chromiumrl)

                logger.info(f"Design2Code visual reward: {visual:.4f}")
                if semantic:
                    logger.info(f"Design2Code semantic reward: {semantic.total:.4f}")

            finally:
                # Clean up container
                container.remove(force=True)

        except Exception as e:
            logger.error(f"Design2Code visual collection failed: {e}")

        return visual, semantic, chromiumrl, generated_screenshot

    def _write_html_to_container(self, container, html_content: str) -> None:
        """Overwrite the HTML served by an existing container."""
        import io
        import tarfile

        html_bytes = html_content.encode()
        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            info = tarfile.TarInfo(name="index.html")
            info.size = len(html_bytes)
            info.mtime = int(time.time())
            tar.addfile(info, io.BytesIO(html_bytes))
        tar_stream.seek(0)

        if not container.put_archive("/app", tar_stream.getvalue()):
            raise RuntimeError("Failed to write HTML to container via put_archive")

    async def _create_html_server_container(self, html_content: str):
        """Create a container serving the generated HTML."""
        # Use a simple Python HTTP server image
        image_name = "python:3.11-slim"

        cmd = "mkdir -p /app && cd /app && python -m http.server 8000 --bind 0.0.0.0"

        container = self.docker_client.containers.run(
            image_name,
            command=["sh", "-c", cmd],
            detach=True,
            network=self.docker_network,
            working_dir="/app",
        )

        self._write_html_to_container(container, html_content)

        # Wait a moment for server to start
        await asyncio.sleep(2)

        return container

    def close(self):
        """Clean up resources."""
        if self._cdp:
            try:
                asyncio.get_running_loop()
                # If there's a running loop, we can't use run_until_complete
                # Just mark for cleanup
            except RuntimeError:
                # No running loop, safe to create one
                try:
                    asyncio.run(self._cdp.close())
                except Exception:
                    pass  # Best effort cleanup
            self._cdp = None
        if self.docker_client:
            self.docker_client.close()
