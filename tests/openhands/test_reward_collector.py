"""
Tests for RewardCollector and RewardBundle.

Tests the fixes for:
1. Local task workdir detection (_get_workdir_for_task)
2. D2C semantic None validation (semantic is optional for D2C)
3. Local task Dockerfiles have git installed
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch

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

    def test_local_task_uses_app_workdir(self):
        """Local tasks with Dockerfile should use /app workdir."""
        # Create a mock RewardCollector
        collector = RewardCollector.__new__(RewardCollector)
        collector.docker_network = "test-network"

        # Mock get_tasks_dir - import is inside the method so patch the source module
        with patch('swe_rl.tasks.docker_builder.get_tasks_dir') as mock_get_tasks_dir:
            # Create a mock path that has a Dockerfile
            mock_tasks_dir = Mock()
            mock_dockerfile_path = Mock()
            mock_dockerfile_path.exists.return_value = True
            mock_tasks_dir.__truediv__ = Mock(return_value=Mock(__truediv__=Mock(return_value=mock_dockerfile_path)))

            mock_get_tasks_dir.return_value = mock_tasks_dir

            workdir = collector._get_workdir_for_task("canary_click")
            assert workdir == "/app"

    def test_swebench_task_uses_testbed_workdir(self):
        """SWE-bench tasks without local Dockerfile should use /testbed."""
        collector = RewardCollector.__new__(RewardCollector)
        collector.docker_network = "test-network"

        # Mock get_tasks_dir - import is inside the method so patch the source module
        with patch('swe_rl.tasks.docker_builder.get_tasks_dir') as mock_get_tasks_dir:
            # Create a mock path where Dockerfile does NOT exist
            mock_tasks_dir = Mock()
            mock_dockerfile_path = Mock()
            mock_dockerfile_path.exists.return_value = False
            mock_tasks_dir.__truediv__ = Mock(return_value=Mock(__truediv__=Mock(return_value=mock_dockerfile_path)))

            mock_get_tasks_dir.return_value = mock_tasks_dir

            workdir = collector._get_workdir_for_task("django__django-10914")
            assert workdir == "/testbed"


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
        # Should show MISSING for semantic when None
        assert "Semantic" in report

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
