"""
Configuration for the rollout system.

Defines RolloutConfig and FlowConfig with all parameters from ROLLOUT.md v8.
Includes validation and CLI argument parsing.
"""

import argparse
import os
from dataclasses import dataclass, field
from typing import Literal, Optional, List


@dataclass
class FlowConfig:
    """
    Rate limiting configuration for backend calls.

    Controls concurrency and rate limits for different backends.
    """

    # Gemini API limits
    gemini_max_concurrent: int = 10
    gemini_rpm_limit: int = 100  # Requests per minute

    # Local VLM limits
    local_vlm_max_concurrent: int = 4

    def __post_init__(self):
        if self.gemini_max_concurrent <= 0:
            raise ValueError(
                f"gemini_max_concurrent must be > 0, got {self.gemini_max_concurrent}"
            )
        if self.gemini_rpm_limit <= 0:
            raise ValueError(
                f"gemini_rpm_limit must be > 0, got {self.gemini_rpm_limit}"
            )
        if self.local_vlm_max_concurrent <= 0:
            raise ValueError(
                f"local_vlm_max_concurrent must be > 0, got {self.local_vlm_max_concurrent}"
            )
        # Concurrent requests should not exceed rate limit
        if self.gemini_max_concurrent > self.gemini_rpm_limit:
            raise ValueError(
                f"gemini_max_concurrent ({self.gemini_max_concurrent}) should not exceed "
                f"gemini_rpm_limit ({self.gemini_rpm_limit})"
            )


@dataclass
class RolloutConfig:
    """
    Main configuration for the rollout system.

    Parameters match ROLLOUT.md v8 specification:
    - No step barriers: each env waits only on its own action
    - No episode barriers: immediate task dispatch when worker ready
    - No batch barriers: InferenceRouter uses max_wait_ms OR max_batch_size
    """

    # Backend selection
    backend: Literal["gemini", "local_vlm"] = "gemini"

    # Workers per node
    workers_per_node: int = 4

    # InferenceRouter settings (WebGym-style: don't wait on stragglers)
    max_batch_size: int = 8
    max_wait_ms: int = 200
    backend_timeout_s: float = 60.0

    # Backpressure: per-env queue size in FairScheduler
    per_env_queue_size: int = 2

    # GRPO configuration
    grpo_k: int = 4  # Number of trajectories per task for GRPO
    grpo_task_timeout_s: float = 600.0  # Abandon stale GRPO groups after this

    # Reset escalation
    cdp_disconnect_threshold: int = 3  # Disconnects before DEGRADED state
    action_timeout_s: float = 120.0  # Timeout waiting for action

    # Userspace reboot
    userspace_reboot_timeout_s: float = 30.0
    cdp_reconnect_max_retries: int = 10
    cdp_reconnect_base_delay_s: float = 1.0

    # Screenshot settings
    screenshot_max_width: int = 1280
    screenshot_max_height: int = 720
    screenshot_quality: int = 80

    # Operation queue settings (per ROLLOUT.md v8 - prevents GPU starvation)
    navigate_queue_size: int = 2
    screenshot_queue_size: int = 4  # Higher for GPU pipelining
    execute_queue_size: int = 2
    eval_queue_size: int = 2

    # NodeManager settings (infrastructure observability)
    node_manager_enabled: bool = True
    node_manager_health_check_interval_s: float = 30.0
    node_manager_log_tail_lines: int = 100
    num_android_sidecars: int = 1  # Number of android-sidecar-{i} containers running

    # Output paths
    output_dir: str = "/home/ray/app/output"
    trajectory_subdir: str = "trajectories"

    # Local VLM settings (only used if backend="local_vlm")
    vllm_url: str = "http://localhost:8000"

    # CDP connection (android-sidecar container)
    cdp_url: str = "ws://android-sidecar-0:9224"

    # ADB host for userspace reboot (android-sidecar container)
    adb_host: str = "android-sidecar-0:5555"

    # Flow control config
    flow_config: FlowConfig = field(default_factory=FlowConfig)

    # Ray configuration
    ray_address: Optional[str] = None  # None = auto-detect or start local
    ray_namespace: str = "skyrl"
    ray_dashboard_host: str = "0.0.0.0"  # Dashboard binding

    def __post_init__(self):
        """Validate configuration values."""
        if self.backend not in ("gemini", "local_vlm"):
            raise ValueError(
                f"backend must be 'gemini' or 'local_vlm', got {self.backend!r}"
            )
        if self.workers_per_node <= 0:
            raise ValueError(
                f"workers_per_node must be > 0, got {self.workers_per_node}"
            )
        if self.max_batch_size <= 0:
            raise ValueError(
                f"max_batch_size must be > 0, got {self.max_batch_size}"
            )
        if self.max_wait_ms < 0:
            raise ValueError(
                f"max_wait_ms must be >= 0, got {self.max_wait_ms}"
            )
        if self.backend_timeout_s <= 0:
            raise ValueError(
                f"backend_timeout_s must be > 0, got {self.backend_timeout_s}"
            )
        if self.per_env_queue_size <= 0:
            raise ValueError(
                f"per_env_queue_size must be > 0, got {self.per_env_queue_size}"
            )
        if self.grpo_k <= 0:
            raise ValueError(f"grpo_k must be > 0, got {self.grpo_k}")
        if self.grpo_task_timeout_s <= 0:
            raise ValueError(
                f"grpo_task_timeout_s must be > 0, got {self.grpo_task_timeout_s}"
            )
        if self.cdp_disconnect_threshold <= 0:
            raise ValueError(
                f"cdp_disconnect_threshold must be > 0, got {self.cdp_disconnect_threshold}"
            )
        if self.action_timeout_s <= 0:
            raise ValueError(
                f"action_timeout_s must be > 0, got {self.action_timeout_s}"
            )
        if self.userspace_reboot_timeout_s <= 0:
            raise ValueError(
                f"userspace_reboot_timeout_s must be > 0, got {self.userspace_reboot_timeout_s}"
            )
        if self.cdp_reconnect_max_retries <= 0:
            raise ValueError(
                f"cdp_reconnect_max_retries must be > 0, got {self.cdp_reconnect_max_retries}"
            )
        if self.screenshot_max_width <= 0:
            raise ValueError(
                f"screenshot_max_width must be > 0, got {self.screenshot_max_width}"
            )
        if self.screenshot_max_height <= 0:
            raise ValueError(
                f"screenshot_max_height must be > 0, got {self.screenshot_max_height}"
            )
        if not 1 <= self.screenshot_quality <= 100:
            raise ValueError(
                f"screenshot_quality must be 1-100, got {self.screenshot_quality}"
            )
        # Queue size validation
        if self.navigate_queue_size <= 0:
            raise ValueError(
                f"navigate_queue_size must be > 0, got {self.navigate_queue_size}"
            )
        if self.screenshot_queue_size <= 0:
            raise ValueError(
                f"screenshot_queue_size must be > 0, got {self.screenshot_queue_size}"
            )
        if self.execute_queue_size <= 0:
            raise ValueError(
                f"execute_queue_size must be > 0, got {self.execute_queue_size}"
            )
        if self.eval_queue_size <= 0:
            raise ValueError(
                f"eval_queue_size must be > 0, got {self.eval_queue_size}"
            )
        # NodeManager validation
        if self.node_manager_health_check_interval_s <= 0:
            raise ValueError(
                f"node_manager_health_check_interval_s must be > 0, got {self.node_manager_health_check_interval_s}"
            )
        if self.node_manager_log_tail_lines < 0:
            raise ValueError(
                f"node_manager_log_tail_lines must be >= 0, got {self.node_manager_log_tail_lines}"
            )

    @classmethod
    def from_cli(cls, args: Optional[List[str]] = None) -> "RolloutConfig":
        """
        Create config from CLI arguments.

        Args:
            args: Command line arguments. If None, uses sys.argv.

        Returns:
            RolloutConfig instance.
        """
        parser = cls._create_parser()
        parsed = parser.parse_args(args)
        return cls._from_namespace(parsed)

    @classmethod
    def _create_parser(cls) -> argparse.ArgumentParser:
        """Create argument parser for RolloutConfig."""
        parser = argparse.ArgumentParser(
            description="Rollout system configuration",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )

        # Backend selection
        parser.add_argument(
            "--backend",
            type=str,
            choices=["gemini", "local_vlm"],
            default="gemini",
            help="Inference backend to use",
        )

        # Workers
        parser.add_argument(
            "--workers-per-node",
            type=int,
            default=4,
            help="Number of EnvActors per node",
        )

        # InferenceRouter
        parser.add_argument(
            "--max-batch-size",
            type=int,
            default=8,
            help="Maximum observations per batch",
        )
        parser.add_argument(
            "--max-wait-ms",
            type=int,
            default=200,
            help="Maximum wait time for batch assembly (WebGym-style)",
        )
        parser.add_argument(
            "--backend-timeout-s",
            type=float,
            default=60.0,
            help="Backend call timeout in seconds",
        )

        # Backpressure
        parser.add_argument(
            "--per-env-queue-size",
            type=int,
            default=2,
            help="Per-env queue size in FairScheduler",
        )

        # GRPO
        parser.add_argument(
            "--grpo-k",
            type=int,
            default=4,
            help="Number of trajectories per task for GRPO",
        )
        parser.add_argument(
            "--grpo-task-timeout-s",
            type=float,
            default=600.0,
            help="Timeout for GRPO task grouping",
        )

        # Reset
        parser.add_argument(
            "--cdp-disconnect-threshold",
            type=int,
            default=3,
            help="CDP disconnects before DEGRADED state",
        )
        parser.add_argument(
            "--action-timeout-s",
            type=float,
            default=120.0,
            help="Timeout waiting for action from InferenceRouter",
        )

        # Userspace reboot
        parser.add_argument(
            "--userspace-reboot-timeout-s",
            type=float,
            default=30.0,
            help="Timeout for userspace reboot",
        )
        parser.add_argument(
            "--cdp-reconnect-max-retries",
            type=int,
            default=10,
            help="Max retries for CDP reconnect after reboot",
        )

        # Screenshot
        parser.add_argument(
            "--screenshot-max-width",
            type=int,
            default=1280,
            help="Maximum screenshot width",
        )
        parser.add_argument(
            "--screenshot-max-height",
            type=int,
            default=720,
            help="Maximum screenshot height",
        )
        parser.add_argument(
            "--screenshot-quality",
            type=int,
            default=80,
            help="WebP quality (1-100)",
        )

        # Operation queues
        parser.add_argument(
            "--navigate-queue-size",
            type=int,
            default=2,
            help="Navigate operation queue size",
        )
        parser.add_argument(
            "--screenshot-queue-size",
            type=int,
            default=4,
            help="Screenshot operation queue size (higher for GPU pipelining)",
        )
        parser.add_argument(
            "--execute-queue-size",
            type=int,
            default=2,
            help="Execute operation queue size",
        )
        parser.add_argument(
            "--eval-queue-size",
            type=int,
            default=2,
            help="Eval operation queue size",
        )

        # NodeManager
        parser.add_argument(
            "--node-manager-enabled",
            type=bool,
            default=True,
            help="Enable NodeManager for infrastructure observability",
        )
        parser.add_argument(
            "--node-manager-health-check-interval-s",
            type=float,
            default=30.0,
            help="Health check interval for NodeManager",
        )
        parser.add_argument(
            "--node-manager-log-tail-lines",
            type=int,
            default=100,
            help="Number of log lines to tail from containers",
        )
        parser.add_argument(
            "--num-android-sidecars",
            type=int,
            default=1,
            help="Number of android-sidecar containers running",
        )

        # Output
        parser.add_argument(
            "--output-dir",
            type=str,
            default="/output",
            help="Output directory for trajectories",
        )

        # Local VLM
        parser.add_argument(
            "--vllm-url",
            type=str,
            default="http://localhost:8000",
            help="vLLM server URL (only for local_vlm backend)",
        )

        # CDP connection
        parser.add_argument(
            "--cdp-url",
            type=str,
            default=os.environ.get("CDP_URL", "ws://android-sidecar-0:9224"),
            help="CDP WebSocket URL for browser connection",
        )

        # Flow control
        parser.add_argument(
            "--gemini-max-concurrent",
            type=int,
            default=10,
            help="Max concurrent Gemini API calls",
        )
        parser.add_argument(
            "--gemini-rpm-limit",
            type=int,
            default=100,
            help="Gemini API requests per minute limit",
        )
        parser.add_argument(
            "--local-vlm-max-concurrent",
            type=int,
            default=4,
            help="Max concurrent local VLM calls",
        )

        # Ray
        parser.add_argument(
            "--ray-address",
            type=str,
            default=None,
            help="Ray cluster address (None = auto-detect or start local)",
        )
        parser.add_argument(
            "--ray-namespace",
            type=str,
            default="skyrl",
            help="Ray namespace for actor isolation",
        )
        parser.add_argument(
            "--ray-dashboard-host",
            type=str,
            default="0.0.0.0",
            help="Ray dashboard host binding",
        )

        return parser

    @classmethod
    def _from_namespace(cls, ns: argparse.Namespace) -> "RolloutConfig":
        """Create config from parsed namespace."""
        flow_config = FlowConfig(
            gemini_max_concurrent=ns.gemini_max_concurrent,
            gemini_rpm_limit=ns.gemini_rpm_limit,
            local_vlm_max_concurrent=ns.local_vlm_max_concurrent,
        )

        return cls(
            backend=ns.backend,
            workers_per_node=ns.workers_per_node,
            max_batch_size=ns.max_batch_size,
            max_wait_ms=ns.max_wait_ms,
            backend_timeout_s=ns.backend_timeout_s,
            per_env_queue_size=ns.per_env_queue_size,
            grpo_k=ns.grpo_k,
            grpo_task_timeout_s=ns.grpo_task_timeout_s,
            cdp_disconnect_threshold=ns.cdp_disconnect_threshold,
            action_timeout_s=ns.action_timeout_s,
            userspace_reboot_timeout_s=ns.userspace_reboot_timeout_s,
            cdp_reconnect_max_retries=ns.cdp_reconnect_max_retries,
            screenshot_max_width=ns.screenshot_max_width,
            screenshot_max_height=ns.screenshot_max_height,
            screenshot_quality=ns.screenshot_quality,
            navigate_queue_size=ns.navigate_queue_size,
            screenshot_queue_size=ns.screenshot_queue_size,
            execute_queue_size=ns.execute_queue_size,
            eval_queue_size=ns.eval_queue_size,
            node_manager_enabled=ns.node_manager_enabled,
            node_manager_health_check_interval_s=ns.node_manager_health_check_interval_s,
            node_manager_log_tail_lines=ns.node_manager_log_tail_lines,
            num_android_sidecars=ns.num_android_sidecars,
            output_dir=ns.output_dir,
            vllm_url=ns.vllm_url,
            cdp_url=ns.cdp_url,
            flow_config=flow_config,
            ray_address=ns.ray_address,
            ray_namespace=ns.ray_namespace,
            ray_dashboard_host=ns.ray_dashboard_host,
        )

    def to_dict(self) -> dict:
        """Serialize config to dictionary."""
        return {
            "backend": self.backend,
            "workers_per_node": self.workers_per_node,
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": self.max_wait_ms,
            "backend_timeout_s": self.backend_timeout_s,
            "per_env_queue_size": self.per_env_queue_size,
            "grpo_k": self.grpo_k,
            "grpo_task_timeout_s": self.grpo_task_timeout_s,
            "cdp_disconnect_threshold": self.cdp_disconnect_threshold,
            "action_timeout_s": self.action_timeout_s,
            "userspace_reboot_timeout_s": self.userspace_reboot_timeout_s,
            "cdp_reconnect_max_retries": self.cdp_reconnect_max_retries,
            "cdp_reconnect_base_delay_s": self.cdp_reconnect_base_delay_s,
            "screenshot_max_width": self.screenshot_max_width,
            "screenshot_max_height": self.screenshot_max_height,
            "screenshot_quality": self.screenshot_quality,
            "navigate_queue_size": self.navigate_queue_size,
            "screenshot_queue_size": self.screenshot_queue_size,
            "execute_queue_size": self.execute_queue_size,
            "eval_queue_size": self.eval_queue_size,
            "node_manager_enabled": self.node_manager_enabled,
            "node_manager_health_check_interval_s": self.node_manager_health_check_interval_s,
            "node_manager_log_tail_lines": self.node_manager_log_tail_lines,
            "num_android_sidecars": self.num_android_sidecars,
            "output_dir": self.output_dir,
            "trajectory_subdir": self.trajectory_subdir,
            "vllm_url": self.vllm_url,
            "cdp_url": self.cdp_url,
            "flow_config": {
                "gemini_max_concurrent": self.flow_config.gemini_max_concurrent,
                "gemini_rpm_limit": self.flow_config.gemini_rpm_limit,
                "local_vlm_max_concurrent": self.flow_config.local_vlm_max_concurrent,
            },
            "ray_address": self.ray_address,
            "ray_namespace": self.ray_namespace,
            "ray_dashboard_host": self.ray_dashboard_host,
        }
