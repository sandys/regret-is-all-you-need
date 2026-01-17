"""
Tests for RewardCollector and RewardBundle.

Tests the fixes for:
1. Local task workdir detection (_get_workdir_for_task)
2. D2C semantic None validation (semantic is optional for D2C)
3. Local task Dockerfiles have git installed
"""

import pytest
from pathlib import Path

from swe_rl.openhands.reward_collector import RewardBundle, RewardCollector
from swe_rl.rewards.semantic_reward import SemanticReward
from swe_rl.rewards.chromiumrl import ChromiumRLReward
from swe_rl.rewards.ground_truth import GroundTruthMetrics
from swe_rl.rewards.test_verification import TestResult


class TestRewardBundleValidation:
    """Tests for RewardBundle.validate() method."""

    def test_swebench_requires_semantic(self):
        """SWE-bench tasks require semantic reward."""
        bundle = RewardBundle(
            instance_id="django__django-10914",
            is_design2code_task=False,
            visual=0.9,
            semantic=None,  # Missing!
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            patch_similarity=0.85,
            test_result=TestResult(
                fail_to_pass_passed=1,
                fail_to_pass_total=1,
            ),
        )

        valid, issues = bundle.validate()
        assert not valid, "SWE-bench should fail validation without semantic"
        assert "Semantic reward missing" in issues

    def test_design2code_semantic_optional(self):
        """Design2Code tasks should NOT require semantic reward."""
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.9,
            semantic=None,  # Explicitly None for D2C
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            ground_truth=GroundTruthMetrics(
                ssim=0.85,
                clip=0.9,
                block_match=0.8,
                text_match=0.75,
                color_match=0.82,
                combined=0.83,
            ),
        )

        valid, issues = bundle.validate()
        assert valid, f"D2C should pass validation without semantic: {issues}"
        assert "Semantic reward missing" not in issues

    def test_design2code_requires_ground_truth(self):
        """Design2Code tasks require ground_truth metrics."""
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.9,
            semantic=None,
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            ground_truth=None,  # Missing!
        )

        valid, issues = bundle.validate()
        assert not valid, "D2C should fail validation without ground_truth"
        assert "Ground truth metrics missing" in issues

    def test_design2code_combined_reward_with_none_semantic(self):
        """D2C combined reward should work when semantic is None."""
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.8,
            semantic=None,  # None for D2C
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            ground_truth=GroundTruthMetrics(
                ssim=0.85,
                clip=0.9,
                block_match=0.8,
                text_match=0.75,
                color_match=0.82,
                combined=0.83,
            ),
        )

        # Should not raise, should return a float
        combined = bundle.combined
        assert isinstance(combined, float)
        assert 0.0 <= combined <= 1.0
        # Semantic contributes 0.0 when None, so combined should still be > 0
        assert combined > 0.0

    def test_swebench_no_patch_similarity_or_test_for_d2c(self):
        """D2C tasks should NOT require patch_similarity or test_result."""
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.9,
            semantic=None,
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            ground_truth=GroundTruthMetrics(
                ssim=0.85,
                clip=0.9,
                block_match=0.8,
                text_match=0.75,
                color_match=0.82,
                combined=0.83,
            ),
            patch_similarity=None,  # Not required for D2C
            test_result=None,  # Not required for D2C
        )

        valid, issues = bundle.validate()
        assert valid, f"D2C should not require patch_similarity or test_result: {issues}"


class TestWorkdirDetection:
    """Tests for _get_workdir_for_task method."""

    def test_canary_task_uses_app_workdir(self):
        """Canary tasks (canary_*) should use /app workdir."""
        collector = RewardCollector.__new__(RewardCollector)
        collector.docker_network = "test-network"

        assert collector._get_workdir_for_task("canary_click") == "/app"
        assert collector._get_workdir_for_task("canary_scroll") == "/app"
        assert collector._get_workdir_for_task("canary_type") == "/app"

    def test_design2code_task_uses_app_workdir(self):
        """Design2Code tasks (design2code_*) should use /app workdir."""
        collector = RewardCollector.__new__(RewardCollector)
        collector.docker_network = "test-network"

        assert collector._get_workdir_for_task("design2code_0000") == "/app"
        assert collector._get_workdir_for_task("design2code_0001") == "/app"
        assert collector._get_workdir_for_task("design2code_9999") == "/app"

    def test_swebench_task_uses_testbed_workdir(self):
        """SWE-bench tasks should use /testbed workdir."""
        collector = RewardCollector.__new__(RewardCollector)
        collector.docker_network = "test-network"

        # Even though django__django-10914 has a Dockerfile in tasks/,
        # it should still use /testbed (not /app)
        assert collector._get_workdir_for_task("django__django-10914") == "/testbed"
        assert collector._get_workdir_for_task("sphinx-doc__sphinx-9320") == "/testbed"
        assert collector._get_workdir_for_task("grommet__grommet-2695") == "/testbed"


class TestDockerfilesHaveGit:
    """Tests to verify local task Dockerfiles have git installed."""

    @pytest.fixture
    def tasks_dir(self):
        """Get the tasks directory path."""
        # Find tasks dir relative to this test file
        test_file = Path(__file__)
        project_root = test_file.parent.parent.parent
        return project_root / "tasks"

    @pytest.mark.parametrize("task_name", [
        "canary_click",
        "canary_scroll",
        "canary_type",
        "design2code_0000",
        "design2code_0001",
        "design2code_0002",
        "design2code_0003",
        "design2code_0004",
    ])
    def test_dockerfile_has_git(self, tasks_dir, task_name):
        """Verify each local task Dockerfile installs git."""
        dockerfile_path = tasks_dir / task_name / "Dockerfile"

        if not dockerfile_path.exists():
            pytest.skip(f"Dockerfile not found: {dockerfile_path}")

        content = dockerfile_path.read_text()

        # Check for git installation
        assert "apt-get" in content and "git" in content, \
            f"{task_name}/Dockerfile should install git"

        # Check for git init
        assert "git init" in content, \
            f"{task_name}/Dockerfile should initialize git repo"

        # Check for initial commit
        assert "git commit" in content, \
            f"{task_name}/Dockerfile should have initial commit for git apply"


class TestRewardBundlePrintReport:
    """Tests for RewardBundle.print_report() with None values."""

    def test_print_report_with_none_semantic(self):
        """print_report should handle None semantic gracefully."""
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.9,
            semantic=None,
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            ground_truth=GroundTruthMetrics(
                ssim=0.85,
                clip=0.9,
                block_match=0.8,
                text_match=0.75,
                color_match=0.82,
                combined=0.83,
            ),
        )

        # Should not raise
        report = bundle.print_report()
        assert isinstance(report, str)
        assert "design2code_0001" in report
        # Should show N/A for semantic when None (D2C task)
        assert "Semantic" in report
        assert "[N/A]" in report or "MISSING" in report

    def test_to_dict_with_none_semantic(self):
        """to_dict should handle None semantic gracefully."""
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.9,
            semantic=None,
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            ground_truth=GroundTruthMetrics(
                ssim=0.85,
                clip=0.9,
                block_match=0.8,
                text_match=0.75,
                color_match=0.82,
                combined=0.83,
            ),
        )

        # Should not raise
        result = bundle.to_dict()
        assert isinstance(result, dict)
        assert result["rewards"]["semantic"] is None

    def test_print_report_with_none_clip_and_text_match(self):
        """
        print_report should handle None clip/text_match in GroundTruthMetrics.

        BUG FIX (Issue #26): GroundTruthMetrics.clip and .text_match can be None
        if dependencies (open_clip, pytesseract) are unavailable. The print_report()
        method tried to format them as .4f without checking for None.

        ROOT CAUSE: GroundTruthMetrics is a dataclass with Optional[float] fields,
        but print_report() assumed all fields were always floats.
        """
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.9,
            semantic=None,
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            # clip and text_match are None (dependencies unavailable)
            ground_truth=GroundTruthMetrics(
                ssim=0.85,
                clip=None,  # open_clip not installed
                block_match=0.8,
                text_match=None,  # pytesseract not installed
                color_match=0.82,
                combined=0.83,
            ),
        )

        # Should NOT raise "unsupported format string passed to NoneType.__format__"
        report = bundle.print_report()
        assert isinstance(report, str)
        assert "design2code_0001" in report
        # Should show N/A for missing dependencies
        assert "N/A" in report or "unavailable" in report.lower()


class TestTestPatchApplication:
    """
    Tests for test_patch application in SWE-bench tasks.

    BUG FIX (Issue #25): SWE-bench tasks were falsely reported as "resolved" because
    the FAIL_TO_PASS tests didn't exist in the test container. The _create_patched_container
    function was only applying the agent's code patch, but NOT the test_patch from SWE-bench.

    ROOT CAUSE: The test_patch is what ADDS the FAIL_TO_PASS test cases to the codebase.
    Without it:
    1. The tests specified in FAIL_TO_PASS don't exist
    2. The test framework might skip/error silently
    3. Old tests run instead (which pass because they don't test the bug)
    4. System falsely claims success
    """

    def test_collect_accepts_test_patch_parameter(self):
        """collect() method should accept test_patch parameter."""
        import inspect
        from swe_rl.openhands.reward_collector import RewardCollector

        sig = inspect.signature(RewardCollector.collect)
        params = list(sig.parameters.keys())

        assert "test_patch" in params, \
            "collect() must accept test_patch parameter for SWE-bench tasks"

    def test_collect_test_reward_accepts_test_patch_parameter(self):
        """_collect_test_reward() method should accept test_patch parameter."""
        import inspect
        from swe_rl.openhands.reward_collector import RewardCollector

        sig = inspect.signature(RewardCollector._collect_test_reward)
        params = list(sig.parameters.keys())

        assert "test_patch" in params, \
            "_collect_test_reward() must accept test_patch parameter"

    def test_create_patched_container_accepts_test_patch_parameter(self):
        """_create_patched_container() method should accept test_patch parameter."""
        import inspect
        from swe_rl.openhands.reward_collector import RewardCollector

        sig = inspect.signature(RewardCollector._create_patched_container)
        params = list(sig.parameters.keys())

        assert "test_patch" in params, \
            "_create_patched_container() must accept test_patch parameter to apply test cases"


class TestEvaluatorTestPatchPropagation:
    """
    Tests for test_patch propagation through the evaluator.

    ROOT CAUSE: The evaluator must pass test_patch from the instance data
    all the way down to the reward collector. Without this, tests falsely pass.
    """

    def test_evaluate_instance_accepts_test_patch_parameter(self):
        """evaluate_instance() method should accept test_patch parameter."""
        import inspect
        from swe_rl.openhands.evaluator import OpenHandsEvaluator

        sig = inspect.signature(OpenHandsEvaluator.evaluate_instance)
        params = list(sig.parameters.keys())

        assert "test_patch" in params, \
            "evaluate_instance() must accept test_patch parameter"

    def test_evaluate_dataset_passes_test_patch(self):
        """evaluate_dataset() should extract and pass test_patch from instance."""
        import inspect
        from swe_rl.openhands.evaluator import OpenHandsEvaluator

        # Check that evaluate_dataset extracts test_patch from instance dict
        # This is verified by inspecting the source code
        import swe_rl.openhands.evaluator as evaluator_module
        source = inspect.getsource(evaluator_module.OpenHandsEvaluator.evaluate_dataset)

        assert 'test_patch' in source, \
            "evaluate_dataset() must pass test_patch to evaluate_instance()"


class TestD2CSemanticRewards:
    """
    Tests for semantic reward computation in Design2Code tasks.

    BUG FIX (Issue #27): Design2Code tasks had semantic = None because there was
    no reference accessibility tree to compare against.

    ROOT CAUSE: The _collect_design2code_visual_rewards function was only capturing
    the generated HTML's accessibility tree but had nothing to compare it to.

    FIX: If reference_html_path is provided, render it in a container, capture its
    accessibility tree, and compare with the generated HTML's a11y tree.
    """

    def test_collect_design2code_visual_rewards_accepts_reference_html_path(self):
        """_collect_design2code_visual_rewards() should accept reference_html_path."""
        import inspect
        from swe_rl.openhands.reward_collector import RewardCollector

        sig = inspect.signature(RewardCollector._collect_design2code_visual_rewards)
        params = list(sig.parameters.keys())

        assert "reference_html_path" in params, \
            "_collect_design2code_visual_rewards() must accept reference_html_path for semantic comparison"

    def test_d2c_semantic_shows_na_when_no_reference_html(self):
        """D2C semantic should show N/A (not FAIL) when no reference HTML is available."""
        bundle = RewardBundle(
            instance_id="design2code_0001",
            is_design2code_task=True,
            visual=0.9,
            semantic=None,  # No reference HTML
            chromiumrl=ChromiumRLReward(
                layout_timing=0.8,
                cls_attribution=0.9,
                compositor=0.7,
                touch_fidelity=0.95,
            ),
            ground_truth=GroundTruthMetrics(
                ssim=0.85,
                clip=0.9,
                block_match=0.8,
                text_match=0.75,
                color_match=0.82,
                combined=0.83,
            ),
        )

        report = bundle.print_report()
        # Should show N/A, not FAIL, for D2C tasks without reference HTML
        assert "[N/A]" in report, "D2C should show [N/A] for semantic, not [FAIL]"
