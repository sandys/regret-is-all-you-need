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

    # Workers per node (default=1 for safe single_worker mode)
    workers_per_node: int = 1

    # CDP isolation strategy for multiple workers per node
    # - "single_worker": Each node has one EnvActor with exclusive browser access (default, safe)
    # - "per_worker_tabs": Each EnvActor creates/owns a dedicated browser tab via CDP Target API
    # NOTE: per_worker_tabs mode shares emulator between workers. Userspace reboot in one worker
    # would kill all workers. Use single_worker (default) unless you have per-worker sidecars.
    cdp_isolation: Literal["single_worker", "per_worker_tabs"] = "single_worker"

    # InferenceRouter settings (WebGym-style: don't wait on stragglers)
    max_batch_size: int = 8
    max_wait_ms: int = 200
    backend_timeout_s: float = 60.0

    # Backpressure: per-env queue size in FairScheduler
    per_env_queue_size: int = 2

    # GRPO configuration
    grpo_k: int = 4  # Number of trajectories per task for GRPO
    grpo_task_timeout_s: float = 600.0  # Abandon stale GRPO groups after this

    # Scheduler configuration (SPEC-ROLLOUT)
    scheduler_type: Literal["fifo", "shds"] = "fifo"
    horizon_policy: Literal["fixed", "bucketed"] = "fixed"
    early_stop_policy: Literal["default", "dom_progress"] = "default"

    # Horizon settings
    max_steps: int = 16  # Default max steps per episode
    bucket_horizons_easy: int = 8  # Max steps for easy tasks
    bucket_horizons_medium: int = 16  # Max steps for medium tasks
    bucket_horizons_hard: int = 32  # Max steps for hard tasks

    # SHDS settings
    shds_easy_ratio: float = 0.7  # Proportion of easy task samples
    shds_medium_ratio: float = 0.2  # Proportion of medium task samples
    shds_hard_ratio: float = 0.1  # Proportion of hard task samples
    shds_seed: int = 0  # Random seed for SHDS sampling

    # DOM progress early stop
    dom_patience: int = 3  # Consecutive stale steps before early stop

    # Episode limit (required for SHDS which samples with replacement)
    max_episodes: Optional[int] = None  # None = run until scheduler exhausted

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

    # Output paths
    output_dir: str = "/home/ray/app/output"
    trajectory_subdir: str = "trajectories"

    # Local VLM settings (only used if backend="local_vlm")
    vllm_url: str = "http://localhost:8000"

    # CDP connection (android-sidecar container)
    # For single_worker mode: use cdp_url directly
    # For per_worker_tabs mode with multiple sidecars: use cdp_url_template
    cdp_url: str = "ws://android-sidecar-0:9224"

    # CDP URL template for multi-sidecar setups (used when workers_per_node > 1)
    # Placeholders: {node_index}, {slot}, {env_id}
    # Example: "ws://android-sidecar-{node_index}-{slot}:9224"
    cdp_url_template: Optional[str] = None

    # ADB host for userspace reboot (android-sidecar container)
    adb_host: str = "android-sidecar-0:5555"

    # ADB host template for multi-sidecar setups (used when workers_per_node > 1)
    # Placeholders: {node_index}, {slot}, {env_id}
    # Example: "android-sidecar-{node_index}-{slot}:5555"
    adb_host_template: Optional[str] = None

    # Flow control config
    flow_config: FlowConfig = field(default_factory=FlowConfig)

    # Ray configuration
    ray_address: Optional[str] = None  # None = auto-detect or start local
    ray_namespace: str = "w8rl"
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
        # CDP isolation validation
        if self.cdp_isolation not in ("single_worker", "per_worker_tabs"):
            raise ValueError(
                f"cdp_isolation must be 'single_worker' or 'per_worker_tabs', got {self.cdp_isolation!r}"
            )
        if self.cdp_isolation == "single_worker" and self.workers_per_node > 1:
            raise ValueError(
                f"workers_per_node > 1 requires cdp_isolation='per_worker_tabs'. "
                f"Set cdp_isolation='per_worker_tabs' or use workers_per_node=1."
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
        # Scheduler validation
        if self.scheduler_type not in ("fifo", "shds"):
            raise ValueError(
                f"scheduler_type must be 'fifo' or 'shds', got {self.scheduler_type!r}"
            )
        if self.horizon_policy not in ("fixed", "bucketed"):
            raise ValueError(
                f"horizon_policy must be 'fixed' or 'bucketed', got {self.horizon_policy!r}"
            )
        if self.early_stop_policy not in ("default", "dom_progress"):
            raise ValueError(
                f"early_stop_policy must be 'default' or 'dom_progress', got {self.early_stop_policy!r}"
            )
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}")
        if self.bucket_horizons_easy <= 0:
            raise ValueError(
                f"bucket_horizons_easy must be > 0, got {self.bucket_horizons_easy}"
            )
        if self.bucket_horizons_medium <= 0:
            raise ValueError(
                f"bucket_horizons_medium must be > 0, got {self.bucket_horizons_medium}"
            )
        if self.bucket_horizons_hard <= 0:
            raise ValueError(
                f"bucket_horizons_hard must be > 0, got {self.bucket_horizons_hard}"
            )
        # SHDS ratios should sum to ~1.0
        shds_sum = self.shds_easy_ratio + self.shds_medium_ratio + self.shds_hard_ratio
        if not 0.99 <= shds_sum <= 1.01:
            raise ValueError(
                f"SHDS ratios must sum to ~1.0, got {shds_sum:.3f}"
            )
        # SHDS requires max_episodes (it samples forever otherwise)
        if self.scheduler_type == "shds" and self.max_episodes is None:
            raise ValueError(
                "SHDS scheduler requires --max-episodes to be set (it samples with replacement forever). "
                "Use --scheduler-type fifo for unbounded evaluation runs."
            )
        if self.dom_patience <= 0:
            raise ValueError(f"dom_patience must be > 0, got {self.dom_patience}")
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
            default=1,
            help="Number of EnvActors per node (default=1 for safe single_worker mode)",
        )
        parser.add_argument(
            "--cdp-isolation",
            type=str,
            choices=["single_worker", "per_worker_tabs"],
            default="single_worker",
            help=(
                "CDP isolation strategy: 'single_worker' (one env per node, exclusive browser access, default) "
                "or 'per_worker_tabs' (multiple envs share browser with dedicated tabs)"
            ),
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

        # Scheduler (SPEC-ROLLOUT)
        parser.add_argument(
            "--scheduler-type",
            type=str,
            choices=["fifo", "shds"],
            default="fifo",
            help="Task scheduler type: fifo or shds (Short-Horizon Diversified)",
        )
        parser.add_argument(
            "--horizon-policy",
            type=str,
            choices=["fixed", "bucketed"],
            default="fixed",
            help="Horizon policy: fixed (same max_steps) or bucketed (per difficulty)",
        )
        parser.add_argument(
            "--early-stop-policy",
            type=str,
            choices=["default", "dom_progress"],
            default="default",
            help="Early stop policy: default or dom_progress (stop if DOM unchanged)",
        )
        parser.add_argument(
            "--max-steps",
            type=int,
            default=16,
            help="Default max steps per episode (used by fixed horizon policy)",
        )
        parser.add_argument(
            "--bucket-horizons-easy",
            type=int,
            default=8,
            help="Max steps for easy tasks (bucketed horizon policy)",
        )
        parser.add_argument(
            "--bucket-horizons-medium",
            type=int,
            default=16,
            help="Max steps for medium tasks (bucketed horizon policy)",
        )
        parser.add_argument(
            "--bucket-horizons-hard",
            type=int,
            default=32,
            help="Max steps for hard tasks (bucketed horizon policy)",
        )
        parser.add_argument(
            "--shds-easy-ratio",
            type=float,
            default=0.7,
            help="SHDS: proportion of easy task samples",
        )
        parser.add_argument(
            "--shds-medium-ratio",
            type=float,
            default=0.2,
            help="SHDS: proportion of medium task samples",
        )
        parser.add_argument(
            "--shds-hard-ratio",
            type=float,
            default=0.1,
            help="SHDS: proportion of hard task samples",
        )
        parser.add_argument(
            "--shds-seed",
            type=int,
            default=0,
            help="SHDS: random seed for sampling",
        )
        parser.add_argument(
            "--dom-patience",
            type=int,
            default=3,
            help="DOM progress early stop: consecutive stale steps before termination",
        )
        parser.add_argument(
            "--max-episodes",
            type=int,
            default=None,
            help="Maximum episodes before stopping (required for SHDS; None = run until scheduler exhausted)",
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
            help="CDP WebSocket URL for browser connection (single worker mode)",
        )
        parser.add_argument(
            "--cdp-url-template",
            type=str,
            default=None,
            help=(
                "CDP URL template for multi-sidecar setups. "
                "Placeholders: {node_index}, {slot}, {env_id}. "
                "Example: ws://android-sidecar-{node_index}-{slot}:9224"
            ),
        )
        parser.add_argument(
            "--adb-host",
            type=str,
            default=os.environ.get("ADB_HOST", "android-sidecar-0:5555"),
            help="ADB host for userspace reboot (single worker mode)",
        )
        parser.add_argument(
            "--adb-host-template",
            type=str,
            default=None,
            help=(
                "ADB host template for multi-sidecar setups. "
                "Placeholders: {node_index}, {slot}, {env_id}. "
                "Example: android-sidecar-{node_index}-{slot}:5555"
            ),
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
            default="w8rl",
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
            cdp_isolation=ns.cdp_isolation,
            max_batch_size=ns.max_batch_size,
            max_wait_ms=ns.max_wait_ms,
            backend_timeout_s=ns.backend_timeout_s,
            per_env_queue_size=ns.per_env_queue_size,
            grpo_k=ns.grpo_k,
            grpo_task_timeout_s=ns.grpo_task_timeout_s,
            # Scheduler config
            scheduler_type=ns.scheduler_type,
            horizon_policy=ns.horizon_policy,
            early_stop_policy=ns.early_stop_policy,
            max_steps=ns.max_steps,
            bucket_horizons_easy=ns.bucket_horizons_easy,
            bucket_horizons_medium=ns.bucket_horizons_medium,
            bucket_horizons_hard=ns.bucket_horizons_hard,
            shds_easy_ratio=ns.shds_easy_ratio,
            shds_medium_ratio=ns.shds_medium_ratio,
            shds_hard_ratio=ns.shds_hard_ratio,
            shds_seed=ns.shds_seed,
            dom_patience=ns.dom_patience,
            max_episodes=ns.max_episodes,
            # Reset config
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
            output_dir=ns.output_dir,
            vllm_url=ns.vllm_url,
            cdp_url=ns.cdp_url,
            cdp_url_template=ns.cdp_url_template,
            adb_host=ns.adb_host,
            adb_host_template=ns.adb_host_template,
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
            "cdp_isolation": self.cdp_isolation,
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": self.max_wait_ms,
            "backend_timeout_s": self.backend_timeout_s,
            "per_env_queue_size": self.per_env_queue_size,
            "grpo_k": self.grpo_k,
            "grpo_task_timeout_s": self.grpo_task_timeout_s,
            # Scheduler config
            "scheduler_type": self.scheduler_type,
            "horizon_policy": self.horizon_policy,
            "early_stop_policy": self.early_stop_policy,
            "max_steps": self.max_steps,
            "bucket_horizons_easy": self.bucket_horizons_easy,
            "bucket_horizons_medium": self.bucket_horizons_medium,
            "bucket_horizons_hard": self.bucket_horizons_hard,
            "shds_easy_ratio": self.shds_easy_ratio,
            "shds_medium_ratio": self.shds_medium_ratio,
            "shds_hard_ratio": self.shds_hard_ratio,
            "shds_seed": self.shds_seed,
            "dom_patience": self.dom_patience,
            "max_episodes": self.max_episodes,
            # Reset config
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
            "output_dir": self.output_dir,
            "trajectory_subdir": self.trajectory_subdir,
            "vllm_url": self.vllm_url,
            "cdp_url": self.cdp_url,
            "cdp_url_template": self.cdp_url_template,
            "adb_host": self.adb_host,
            "adb_host_template": self.adb_host_template,
            "flow_config": {
                "gemini_max_concurrent": self.flow_config.gemini_max_concurrent,
                "gemini_rpm_limit": self.flow_config.gemini_rpm_limit,
                "local_vlm_max_concurrent": self.flow_config.local_vlm_max_concurrent,
            },
            "ray_address": self.ray_address,
            "ray_namespace": self.ray_namespace,
            "ray_dashboard_host": self.ray_dashboard_host,
        }
