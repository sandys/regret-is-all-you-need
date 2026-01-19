"""
Unit tests for rollout configuration.

Tests default values, validation, and CLI parsing per ROLLOUT.md v8 spec.
"""

import pytest
from w8_rl.rollout.config import RolloutConfig, FlowConfig


class TestFlowConfig:
    """Tests for FlowConfig dataclass."""

    def test_flow_config_defaults(self):
        """FlowConfig has correct default values."""
        config = FlowConfig()
        assert config.gemini_max_concurrent == 10
        assert config.gemini_rpm_limit == 100
        assert config.local_vlm_max_concurrent == 4

    def test_flow_config_custom_values(self):
        """FlowConfig accepts custom values."""
        config = FlowConfig(
            gemini_max_concurrent=20,
            gemini_rpm_limit=200,
            local_vlm_max_concurrent=8,
        )
        assert config.gemini_max_concurrent == 20
        assert config.gemini_rpm_limit == 200
        assert config.local_vlm_max_concurrent == 8

    def test_flow_config_invalid_gemini_concurrent(self):
        """FlowConfig rejects invalid gemini_max_concurrent."""
        with pytest.raises(ValueError, match="gemini_max_concurrent"):
            FlowConfig(gemini_max_concurrent=0)
        with pytest.raises(ValueError, match="gemini_max_concurrent"):
            FlowConfig(gemini_max_concurrent=-1)

    def test_flow_config_invalid_gemini_rpm(self):
        """FlowConfig rejects invalid gemini_rpm_limit."""
        with pytest.raises(ValueError, match="gemini_rpm_limit"):
            FlowConfig(gemini_rpm_limit=0)
        with pytest.raises(ValueError, match="gemini_rpm_limit"):
            FlowConfig(gemini_rpm_limit=-1)

    def test_flow_config_invalid_local_vlm_concurrent(self):
        """FlowConfig rejects invalid local_vlm_max_concurrent."""
        with pytest.raises(ValueError, match="local_vlm_max_concurrent"):
            FlowConfig(local_vlm_max_concurrent=0)

    def test_flow_config_concurrent_exceeds_rpm(self):
        """FlowConfig rejects concurrent > rpm_limit."""
        with pytest.raises(ValueError, match="should not exceed"):
            FlowConfig(gemini_max_concurrent=200, gemini_rpm_limit=100)


class TestRolloutConfigDefaults:
    """Tests for RolloutConfig default values (per ROLLOUT.md v8 spec)."""

    def test_rollout_config_defaults(self):
        """RolloutConfig has ROLLOUT.md v8 default values."""
        config = RolloutConfig()

        # Backend
        assert config.backend == "gemini"

        # Workers (default=1 for safe single_worker mode)
        assert config.workers_per_node == 1
        # CDP isolation (default=single_worker for safe default)
        assert config.cdp_isolation == "single_worker"

        # InferenceRouter (WebGym-style)
        assert config.max_batch_size == 8
        assert config.max_wait_ms == 200  # Don't wait on stragglers
        assert config.backend_timeout_s == 60.0

        # Backpressure
        assert config.per_env_queue_size == 2

        # GRPO
        assert config.grpo_k == 4
        assert config.grpo_task_timeout_s == 600.0

        # Reset
        assert config.cdp_disconnect_threshold == 3
        assert config.action_timeout_s == 120.0

        # Screenshot
        assert config.screenshot_max_width == 1280
        assert config.screenshot_max_height == 720
        assert config.screenshot_quality == 80

    def test_rollout_config_has_flow_config(self):
        """RolloutConfig includes FlowConfig with defaults."""
        config = RolloutConfig()
        assert isinstance(config.flow_config, FlowConfig)
        assert config.flow_config.gemini_max_concurrent == 10
        assert config.flow_config.gemini_rpm_limit == 100


class TestRolloutConfigValidation:
    """Tests for RolloutConfig validation."""

    def test_invalid_backend(self):
        """RolloutConfig rejects invalid backend."""
        with pytest.raises(ValueError, match="backend"):
            RolloutConfig(backend="openai")  # type: ignore

    def test_invalid_workers_per_node(self):
        """RolloutConfig rejects invalid workers_per_node."""
        with pytest.raises(ValueError, match="workers_per_node"):
            RolloutConfig(workers_per_node=0)
        with pytest.raises(ValueError, match="workers_per_node"):
            RolloutConfig(workers_per_node=-1)

    def test_invalid_max_batch_size(self):
        """RolloutConfig rejects invalid max_batch_size."""
        with pytest.raises(ValueError, match="max_batch_size"):
            RolloutConfig(max_batch_size=0)

    def test_invalid_max_wait_ms(self):
        """RolloutConfig rejects negative max_wait_ms."""
        with pytest.raises(ValueError, match="max_wait_ms"):
            RolloutConfig(max_wait_ms=-100)

    def test_zero_max_wait_ms_allowed(self):
        """RolloutConfig allows max_wait_ms=0 (no waiting)."""
        config = RolloutConfig(max_wait_ms=0)
        assert config.max_wait_ms == 0

    def test_invalid_backend_timeout(self):
        """RolloutConfig rejects invalid backend_timeout_s."""
        with pytest.raises(ValueError, match="backend_timeout_s"):
            RolloutConfig(backend_timeout_s=0)
        with pytest.raises(ValueError, match="backend_timeout_s"):
            RolloutConfig(backend_timeout_s=-1.0)

    def test_invalid_per_env_queue_size(self):
        """RolloutConfig rejects invalid per_env_queue_size."""
        with pytest.raises(ValueError, match="per_env_queue_size"):
            RolloutConfig(per_env_queue_size=0)

    def test_invalid_grpo_k(self):
        """RolloutConfig rejects invalid grpo_k."""
        with pytest.raises(ValueError, match="grpo_k"):
            RolloutConfig(grpo_k=0)

    def test_invalid_grpo_task_timeout(self):
        """RolloutConfig rejects invalid grpo_task_timeout_s."""
        with pytest.raises(ValueError, match="grpo_task_timeout_s"):
            RolloutConfig(grpo_task_timeout_s=0)

    def test_invalid_cdp_disconnect_threshold(self):
        """RolloutConfig rejects invalid cdp_disconnect_threshold."""
        with pytest.raises(ValueError, match="cdp_disconnect_threshold"):
            RolloutConfig(cdp_disconnect_threshold=0)

    def test_invalid_action_timeout(self):
        """RolloutConfig rejects invalid action_timeout_s."""
        with pytest.raises(ValueError, match="action_timeout_s"):
            RolloutConfig(action_timeout_s=0)

    def test_invalid_screenshot_dimensions(self):
        """RolloutConfig rejects invalid screenshot dimensions."""
        with pytest.raises(ValueError, match="screenshot_max_width"):
            RolloutConfig(screenshot_max_width=0)
        with pytest.raises(ValueError, match="screenshot_max_height"):
            RolloutConfig(screenshot_max_height=0)

    def test_invalid_screenshot_quality(self):
        """RolloutConfig rejects invalid screenshot_quality."""
        with pytest.raises(ValueError, match="screenshot_quality"):
            RolloutConfig(screenshot_quality=0)
        with pytest.raises(ValueError, match="screenshot_quality"):
            RolloutConfig(screenshot_quality=101)

    def test_valid_screenshot_quality_boundaries(self):
        """RolloutConfig accepts valid screenshot_quality boundaries."""
        config_min = RolloutConfig(screenshot_quality=1)
        assert config_min.screenshot_quality == 1

        config_max = RolloutConfig(screenshot_quality=100)
        assert config_max.screenshot_quality == 100


class TestRolloutConfigCLI:
    """Tests for RolloutConfig CLI parsing."""

    def test_config_from_cli_defaults(self):
        """Config from empty CLI uses defaults."""
        config = RolloutConfig.from_cli([])
        assert config.backend == "gemini"
        assert config.workers_per_node == 1  # Safe default
        assert config.cdp_isolation == "single_worker"  # Safe default
        assert config.max_batch_size == 8
        assert config.max_wait_ms == 200

    def test_config_from_cli_backend(self):
        """Config parses --backend correctly."""
        config_gemini = RolloutConfig.from_cli(["--backend", "gemini"])
        assert config_gemini.backend == "gemini"

        config_local = RolloutConfig.from_cli(["--backend", "local_vlm"])
        assert config_local.backend == "local_vlm"

    def test_config_from_cli_workers(self):
        """Config parses --workers-per-node correctly."""
        # workers_per_node > 1 requires cdp_isolation='per_worker_tabs'
        config = RolloutConfig.from_cli([
            "--workers-per-node", "8",
            "--cdp-isolation", "per_worker_tabs",
        ])
        assert config.workers_per_node == 8
        assert config.cdp_isolation == "per_worker_tabs"

    def test_config_from_cli_inference_router(self):
        """Config parses InferenceRouter settings."""
        config = RolloutConfig.from_cli([
            "--max-batch-size", "16",
            "--max-wait-ms", "500",
            "--backend-timeout-s", "120.0",
        ])
        assert config.max_batch_size == 16
        assert config.max_wait_ms == 500
        assert config.backend_timeout_s == 120.0

    def test_config_from_cli_grpo(self):
        """Config parses GRPO settings."""
        config = RolloutConfig.from_cli([
            "--grpo-k", "8",
            "--grpo-task-timeout-s", "300.0",
        ])
        assert config.grpo_k == 8
        assert config.grpo_task_timeout_s == 300.0

    def test_config_from_cli_reset(self):
        """Config parses reset settings."""
        config = RolloutConfig.from_cli([
            "--cdp-disconnect-threshold", "5",
            "--action-timeout-s", "60.0",
        ])
        assert config.cdp_disconnect_threshold == 5
        assert config.action_timeout_s == 60.0

    def test_config_from_cli_screenshot(self):
        """Config parses screenshot settings."""
        config = RolloutConfig.from_cli([
            "--screenshot-max-width", "1920",
            "--screenshot-max-height", "1080",
            "--screenshot-quality", "90",
        ])
        assert config.screenshot_max_width == 1920
        assert config.screenshot_max_height == 1080
        assert config.screenshot_quality == 90

    def test_config_from_cli_flow_control(self):
        """Config parses flow control settings."""
        config = RolloutConfig.from_cli([
            "--gemini-max-concurrent", "20",
            "--gemini-rpm-limit", "200",
            "--local-vlm-max-concurrent", "8",
        ])
        assert config.flow_config.gemini_max_concurrent == 20
        assert config.flow_config.gemini_rpm_limit == 200
        assert config.flow_config.local_vlm_max_concurrent == 8

    def test_config_from_cli_output(self):
        """Config parses output settings."""
        config = RolloutConfig.from_cli([
            "--output-dir", "/custom/output",
        ])
        assert config.output_dir == "/custom/output"

    def test_config_from_cli_vllm(self):
        """Config parses vLLM URL."""
        config = RolloutConfig.from_cli([
            "--vllm-url", "http://vllm:8080",
        ])
        assert config.vllm_url == "http://vllm:8080"

    def test_config_from_cli_multiple_args(self):
        """Config parses multiple arguments together."""
        # workers_per_node > 1 requires cdp_isolation='per_worker_tabs'
        config = RolloutConfig.from_cli([
            "--backend", "local_vlm",
            "--workers-per-node", "2",
            "--cdp-isolation", "per_worker_tabs",
            "--max-batch-size", "4",
            "--grpo-k", "2",
        ])
        assert config.backend == "local_vlm"
        assert config.workers_per_node == 2
        assert config.cdp_isolation == "per_worker_tabs"
        assert config.max_batch_size == 4
        assert config.grpo_k == 2


class TestRolloutConfigSerialization:
    """Tests for RolloutConfig serialization."""

    def test_config_to_dict(self):
        """Config serializes to dict correctly."""
        # workers_per_node > 1 requires cdp_isolation='per_worker_tabs'
        config = RolloutConfig(
            backend="local_vlm",
            workers_per_node=8,
            cdp_isolation="per_worker_tabs",
            grpo_k=2,
        )
        d = config.to_dict()

        assert d["backend"] == "local_vlm"
        assert d["workers_per_node"] == 8
        assert d["cdp_isolation"] == "per_worker_tabs"
        assert d["grpo_k"] == 2
        assert "flow_config" in d
        assert d["flow_config"]["gemini_max_concurrent"] == 10

    def test_config_to_dict_includes_all_fields(self):
        """Config dict includes all configuration fields."""
        config = RolloutConfig()
        d = config.to_dict()

        required_fields = [
            "backend",
            "workers_per_node",
            "max_batch_size",
            "max_wait_ms",
            "backend_timeout_s",
            "per_env_queue_size",
            "grpo_k",
            "grpo_task_timeout_s",
            "cdp_disconnect_threshold",
            "action_timeout_s",
            "userspace_reboot_timeout_s",
            "cdp_reconnect_max_retries",
            "screenshot_max_width",
            "screenshot_max_height",
            "screenshot_quality",
            "output_dir",
            "trajectory_subdir",
            "vllm_url",
            "flow_config",
        ]

        for field in required_fields:
            assert field in d, f"Missing field: {field}"


class TestRolloutConfigCustomValues:
    """Tests for RolloutConfig with custom values."""

    def test_config_with_all_custom_values(self):
        """Config accepts all custom values."""
        flow_config = FlowConfig(
            gemini_max_concurrent=5,
            gemini_rpm_limit=50,
            local_vlm_max_concurrent=2,
        )
        # workers_per_node > 1 requires cdp_isolation='per_worker_tabs'
        config = RolloutConfig(
            backend="local_vlm",
            workers_per_node=2,
            cdp_isolation="per_worker_tabs",
            max_batch_size=4,
            max_wait_ms=100,
            backend_timeout_s=30.0,
            per_env_queue_size=1,
            grpo_k=2,
            grpo_task_timeout_s=300.0,
            cdp_disconnect_threshold=2,
            action_timeout_s=60.0,
            userspace_reboot_timeout_s=15.0,
            cdp_reconnect_max_retries=5,
            screenshot_max_width=640,
            screenshot_max_height=480,
            screenshot_quality=50,
            output_dir="/custom",
            vllm_url="http://localhost:9000",
            flow_config=flow_config,
        )

        assert config.backend == "local_vlm"
        assert config.workers_per_node == 2
        assert config.max_batch_size == 4
        assert config.max_wait_ms == 100
        assert config.backend_timeout_s == 30.0
        assert config.per_env_queue_size == 1
        assert config.grpo_k == 2
        assert config.grpo_task_timeout_s == 300.0
        assert config.cdp_disconnect_threshold == 2
        assert config.action_timeout_s == 60.0
        assert config.userspace_reboot_timeout_s == 15.0
        assert config.cdp_reconnect_max_retries == 5
        assert config.screenshot_max_width == 640
        assert config.screenshot_max_height == 480
        assert config.screenshot_quality == 50
        assert config.output_dir == "/custom"
        assert config.vllm_url == "http://localhost:9000"
        assert config.flow_config.gemini_max_concurrent == 5
