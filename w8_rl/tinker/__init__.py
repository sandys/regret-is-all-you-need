"""
Tinker RL Environment Format for W8-RL.

This module provides a Tinker Cookbook-compatible interface for W8-RL's
Design2Code tasks. It wraps EnvActor directly (like SkyRL and OpenEnv)
to enable token-based RL training with Tinker.

Key classes:
- TinkerEnvAdapter: Async env interface for single task/episode
- W8RLRenderer: ObsRef ↔ token conversion
- W8RLEnvGroupBuilder: Creates env groups for GRPO training
- W8RLRLDataset: Batch iterator over tasks

Usage:
    from w8_rl.tinker import (
        TinkerEnvAdapter,
        W8RLRenderer,
        W8RLEnvGroupBuilder,
        W8RLRLDataset,
        TinkerConfig,
    )

    # Create renderer with tokenizer
    tokenizer = load_tokenizer("Qwen/Qwen2.5-7B-Instruct")
    renderer = W8RLRenderer(tokenizer)

    # Load tasks
    tasks = load_design2code_tasks("/path/to/tasks")
    dataset = W8RLRLDataset(tasks, renderer, group_size=4, batch_size=8)

    # Training loop
    for batch in dataset:
        for builder in batch:
            envs = builder.make_envs()
            # ... run rollouts with Tinker ...
"""

from w8_rl.tinker.types import (
    Action,
    Logprobs,
    Metrics,
    Logs,
    StopCondition,
    StepResult,
    TokensWithLogprobs,
    Transition,
    Trajectory,
    TaskPayload,
)
from w8_rl.tinker.config import (
    TinkerConfig,
    DesignToCodeConfig,
)
from w8_rl.tinker.ray_utils import (
    await_ray,
    await_ray_batch,
    is_ray_initialized,
    init_ray_if_needed,
    DEFAULT_RAY_TIMEOUT_S,
)
from w8_rl.tinker.renderer import W8RLRenderer
from w8_rl.tinker.env_adapter import TinkerEnvAdapter
from w8_rl.tinker.dataset import (
    W8RLEnvGroupBuilder,
    W8RLRLDataset,
    load_design2code_tasks,
    load_griddly_tasks,
)
from w8_rl.tinker.compat import (
    TinkerNotAvailableError,
    get_tinker_client,
    load_tokenizer,
    create_model_input,
    StubPolicy,
    MockTinkerClient,
)
from w8_rl.tinker.training import (
    TrainingDatum,
    TrainingBatch,
    TrajectoryWithAdvantage,
    AdamParams,
    TinkerTrainingClient,
    MockTrainingClient,
    compute_group_advantages,
    compute_advantages_flat,
    assemble_training_data,
    compute_training_metrics,
)

__all__ = [
    # Types
    "Action",
    "Logprobs",
    "Metrics",
    "Logs",
    "StopCondition",
    "StepResult",
    "TokensWithLogprobs",
    "Transition",
    "Trajectory",
    "TaskPayload",
    # Config
    "TinkerConfig",
    "DesignToCodeConfig",
    # Ray utilities
    "await_ray",
    "await_ray_batch",
    "is_ray_initialized",
    "init_ray_if_needed",
    "DEFAULT_RAY_TIMEOUT_S",
    # Core classes
    "W8RLRenderer",
    "TinkerEnvAdapter",
    "W8RLEnvGroupBuilder",
    "W8RLRLDataset",
    # Data loading
    "load_design2code_tasks",
    "load_griddly_tasks",
    # Compatibility
    "TinkerNotAvailableError",
    "get_tinker_client",
    "load_tokenizer",
    "create_model_input",
    "StubPolicy",
    "MockTinkerClient",
    # Training utilities
    "TrainingDatum",
    "TrainingBatch",
    "TrajectoryWithAdvantage",
    "AdamParams",
    "TinkerTrainingClient",
    "MockTrainingClient",
    "compute_group_advantages",
    "compute_advantages_flat",
    "assemble_training_data",
    "compute_training_metrics",
]
