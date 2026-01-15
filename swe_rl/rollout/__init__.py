"""
Rollout system for SWE-RL.

Implements WebGym-style async rollout with:
- No step barriers: each env waits only on its own action
- No episode barriers: immediate task dispatch when worker ready
- No batch barriers: InferenceRouter uses max_wait_ms OR max_batch_size

Components:
- EnvActor: 8-state machine for environment interaction
- InferenceRouter: Per-node action routing with FairScheduler
- EnvMaster: Task allocation without episode barriers
- TrainerActor: GRPO trajectory grouping

See ROLLOUT.md for full specification.
"""

from swe_rl.rollout.messages import (
    ActionType,
    ActionSpec,
    ObsRef,
    ObsReady,
    ActionReady,
    Transition,
    TrajectoryChunk,
    EnvError,
    StartEpisode,
    WorkerReady,
)
from swe_rl.rollout.config import RolloutConfig, FlowConfig
from swe_rl.rollout.env_reset import (
    ResetMetrics,
    EnvironmentResetter,
    userspace_reboot,
    app_reset,
    reconnect_cdp,
    reset_environment,
)
from swe_rl.rollout.screenshot import (
    ScreenshotMetrics,
    ScreenshotManager,
    AsyncScreenshotManager,
    create_screenshot_manager,
)
from swe_rl.rollout.policy_backend import (
    BackendMetrics,
    PolicyBackend,
    GeminiBackend,
    LocalVLMBackend,
    create_backend,
)
from swe_rl.rollout.flow_control import (
    FairScheduler,
    BatchCollector,
)
from swe_rl.rollout.inference_router import (
    RouterState,
    InferenceRouter,
)
from swe_rl.rollout.env_actor import (
    EnvState,
    EnvMetrics,
    EnvActor,
)
from swe_rl.rollout.env_master import (
    MasterState,
    NodeHealth,
    MasterMetrics,
    EnvMaster,
)
from swe_rl.rollout.trainer_actor import (
    Trajectory,
    TrainerMetrics,
    TrainerActor,
)
from swe_rl.rollout.coordinator import (
    NodeInfo,
    CoordinatorMetrics,
    RolloutCoordinator,
)
from swe_rl.rollout.schedulers import (
    TaskScheduler,
    TaskStats,
    ema_update,
    FifoScheduler,
    ShdsScheduler,
)
from swe_rl.rollout.horizon import (
    HorizonPolicy,
    FixedHorizonPolicy,
    BucketedHorizonPolicy,
)
from swe_rl.rollout.early_stop import (
    EarlyStopPolicy,
    DefaultStopPolicy,
    DomProgressStopPolicy,
)

__all__ = [
    # Messages
    "ActionType",
    "ActionSpec",
    "ObsRef",
    "ObsReady",
    "ActionReady",
    "Transition",
    "TrajectoryChunk",
    "EnvError",
    "StartEpisode",
    "WorkerReady",
    # Config
    "RolloutConfig",
    "FlowConfig",
    # Environment Reset
    "ResetMetrics",
    "EnvironmentResetter",
    "userspace_reboot",
    "app_reset",
    "reconnect_cdp",
    "reset_environment",
    # Screenshot
    "ScreenshotMetrics",
    "ScreenshotManager",
    "AsyncScreenshotManager",
    "create_screenshot_manager",
    # Policy Backend
    "BackendMetrics",
    "PolicyBackend",
    "GeminiBackend",
    "LocalVLMBackend",
    "create_backend",
    # Flow Control
    "FairScheduler",
    "BatchCollector",
    # Inference Router
    "RouterState",
    "InferenceRouter",
    # EnvActor
    "EnvState",
    "EnvMetrics",
    "EnvActor",
    # EnvMaster
    "MasterState",
    "NodeHealth",
    "MasterMetrics",
    "EnvMaster",
    # TrainerActor
    "Trajectory",
    "TrainerMetrics",
    "TrainerActor",
    # Coordinator
    "NodeInfo",
    "CoordinatorMetrics",
    "RolloutCoordinator",
    # Schedulers (SPEC-ROLLOUT)
    "TaskScheduler",
    "TaskStats",
    "ema_update",
    "FifoScheduler",
    "ShdsScheduler",
    # Horizon Policies (SPEC-ROLLOUT)
    "HorizonPolicy",
    "FixedHorizonPolicy",
    "BucketedHorizonPolicy",
    # Early Stop Policies (SPEC-ROLLOUT)
    "EarlyStopPolicy",
    "DefaultStopPolicy",
    "DomProgressStopPolicy",
]
