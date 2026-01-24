"""
Type definitions for Tinker RL integration.

Based on Tinker Cookbook's rl/types.py, adapted for W8-RL's environment format.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, TypeAlias, TYPE_CHECKING

if TYPE_CHECKING:
    pass

# Core type aliases
Action: TypeAlias = list[int]  # Token IDs from sampler
Logprobs: TypeAlias = list[float]  # Log probabilities
Metrics: TypeAlias = Dict[str, float | int]
Logs: TypeAlias = Dict[str, Any]


@dataclass
class StopCondition:
    """
    Stop condition for token generation.

    Controls when the sampler should stop generating tokens.
    """

    max_tokens: int = 512
    stop_sequences: List[str] = field(default_factory=list)
    include_stop_sequence: bool = True


@dataclass
class TokensWithLogprobs:
    """Token sequence with associated log probabilities."""

    tokens: Action
    logprobs: Logprobs


@dataclass
class StepResult:
    """
    Result from an environment step.

    Contains reward, done flag, next observation, and optional metrics/logs.
    """

    reward: float
    episode_done: bool
    next_observation: Any  # tinker.ModelInput when available
    next_stop_condition: StopCondition
    metrics: Metrics = field(default_factory=dict)
    logs: Logs = field(default_factory=dict)


@dataclass
class Transition:
    """
    A single transition in a trajectory.

    Records pre-action state, action taken, and resulting reward/done status.
    """

    ob: Any  # Observation (tinker.ModelInput)
    ac: TokensWithLogprobs  # Action with log probs
    reward: float
    episode_done: bool
    metrics: Metrics = field(default_factory=dict)
    logs: Logs = field(default_factory=dict)


@dataclass
class Trajectory:
    """
    Complete trajectory of transitions.

    Contains all transitions from episode start to termination.
    """

    transitions: List[Transition]
    final_ob: Any  # Terminal observation


@dataclass
class TaskPayload:
    """
    Task payload for Design2Code tasks.

    Contains all fields required by EnvActor for reset_external().
    """

    task_type: str  # "design2code"
    instance_id: str  # Task identifier (e.g., "design2code_0000")
    problem_statement: str  # Task description
    reference_image: str  # Path to ground truth image
    reference_html: str = ""  # Path to ground truth HTML (optional)
    task_dir: str = ""  # Path to task directory (optional)
    max_steps: int = 1  # Design2Code is single-step
    serve_url: str = ""  # URL of task container (optional)
    serve_port: int = 8000  # Port of task container

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for EnvActor."""
        return {
            "task_type": self.task_type,
            "task_id": self.instance_id,
            "instance_id": self.instance_id,
            "problem_statement": self.problem_statement,
            "reference_image": self.reference_image,
            "reference_html": self.reference_html,
            "task_dir": self.task_dir,
            "max_steps": self.max_steps,
            "serve_url": self.serve_url,
            "serve_port": self.serve_port,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskPayload":
        """Create from dictionary."""
        return cls(
            task_type=data.get("task_type", "design2code"),
            instance_id=data.get("instance_id", data.get("task_id", "")),
            problem_statement=data.get("problem_statement", ""),
            reference_image=data.get("reference_image", ""),
            reference_html=data.get("reference_html", ""),
            task_dir=data.get("task_dir", ""),
            max_steps=data.get("max_steps", 1),
            serve_url=data.get("serve_url", ""),
            serve_port=data.get("serve_port", 8000),
        )
