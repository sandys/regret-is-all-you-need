"""
Message types for the rollout system.

All messages include (env_id, episode_epoch, step_id) for correctness validation.
Messages are idempotent - duplicate deliveries are safe to drop.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union
import time


class ActionType(str, Enum):
    """Supported action types."""
    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    NAVIGATE = "navigate"
    FINISH = "finish"
    ABORT = "abort"
    NOOP = "noop"
    SUBMIT = "submit"  # Design2Code HTML submission


@dataclass
class ActionSpec:
    """
    Specification for an action to execute.

    Different action types use different fields:
    - click: x, y (coordinates)
    - type: text
    - scroll: direction, amount
    - navigate: url
    - submit: content (HTML for Design2Code)
    - finish/abort/noop: no extra fields
    """
    type: ActionType
    x: Optional[int] = None
    y: Optional[int] = None
    text: Optional[str] = None
    direction: Optional[str] = None  # "up", "down", "left", "right"
    amount: Optional[int] = None
    url: Optional[str] = None
    content: Optional[str] = None  # HTML content for submit action
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        # Convert string to enum if needed
        if isinstance(self.type, str):
            self.type = ActionType(self.type)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        result = {"type": self.type.value}
        if self.x is not None:
            result["x"] = self.x
        if self.y is not None:
            result["y"] = self.y
        if self.text is not None:
            result["text"] = self.text
        if self.direction is not None:
            result["direction"] = self.direction
        if self.amount is not None:
            result["amount"] = self.amount
        if self.url is not None:
            result["url"] = self.url
        if self.content is not None:
            result["content"] = self.content
        if self.metadata is not None:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActionSpec":
        """Deserialize from dictionary."""
        return cls(
            type=ActionType(data["type"]),
            x=data.get("x"),
            y=data.get("y"),
            text=data.get("text"),
            direction=data.get("direction"),
            amount=data.get("amount"),
            url=data.get("url"),
            content=data.get("content"),
            metadata=data.get("metadata"),
        )


@dataclass
class ObsRef:
    """
    Reference to an observation (screenshot + metadata).

    LOCALITY HANDLING:
    -----------------
    The screenshot_path is a LOCAL filesystem path (e.g., /tmp/rollout/screenshots/...)
    on the node where the EnvActor runs.

    For multi-node deployments without shared filesystem, the InferenceRouter
    loads screenshot bytes locally and populates screenshot_bytes before sending
    to a centralized PolicyBackendActor. This enables IMPALA/SEED-RL style
    architecture where a single backend serves all nodes.

    The backend should:
    1. Use screenshot_bytes if present (multi-node, bytes sent over wire)
    2. Fall back to screenshot_path if bytes are None (single-node, local read)
    """
    env_id: int
    episode_epoch: int
    step_id: int
    screenshot_path: str  # Local path (per-node)
    url: str
    signals: Dict[str, Any] = field(default_factory=dict)
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    dom_ref: Optional[str] = None
    screenshot_bytes: Optional[bytes] = None  # Loaded by router for remote backends

    def __post_init__(self):
        if self.episode_epoch < 0:
            raise ValueError(f"episode_epoch must be >= 0, got {self.episode_epoch}")
        if self.step_id < 0:
            raise ValueError(f"step_id must be >= 0, got {self.step_id}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary.

        Note: screenshot_bytes is NOT serialized - it's transient data
        populated by the router for remote backend calls via Ray.
        """
        return {
            "env_id": self.env_id,
            "episode_epoch": self.episode_epoch,
            "step_id": self.step_id,
            "screenshot_path": self.screenshot_path,
            "url": self.url,
            "signals": self.signals,
            "timestamp_ms": self.timestamp_ms,
            "dom_ref": self.dom_ref,
            # screenshot_bytes intentionally omitted (transient)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObsRef":
        """Deserialize from dictionary."""
        return cls(
            env_id=data["env_id"],
            episode_epoch=data["episode_epoch"],
            step_id=data["step_id"],
            screenshot_path=data["screenshot_path"],
            url=data["url"],
            signals=data.get("signals", {}),
            timestamp_ms=data.get("timestamp_ms", int(time.time() * 1000)),
            dom_ref=data.get("dom_ref"),
            # screenshot_bytes defaults to None (loaded by router if needed)
        )


@dataclass
class ObsReady:
    """
    Message from EnvActor to InferenceRouter indicating an observation is ready.

    Contains an ObsRef with the screenshot path and metadata.
    The deadline_ms is optional hint for time-sensitive processing.
    """
    env_id: int
    episode_epoch: int
    step_id: int
    obs_ref: ObsRef
    task_id: Optional[str] = None
    deadline_ms: Optional[int] = None

    def __post_init__(self):
        if self.episode_epoch < 0:
            raise ValueError(f"episode_epoch must be >= 0, got {self.episode_epoch}")
        if self.step_id < 0:
            raise ValueError(f"step_id must be >= 0, got {self.step_id}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "env_id": self.env_id,
            "episode_epoch": self.episode_epoch,
            "step_id": self.step_id,
            "obs_ref": self.obs_ref.to_dict(),
            "task_id": self.task_id,
            "deadline_ms": self.deadline_ms,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObsReady":
        """Deserialize from dictionary."""
        return cls(
            env_id=data["env_id"],
            episode_epoch=data["episode_epoch"],
            step_id=data["step_id"],
            obs_ref=ObsRef.from_dict(data["obs_ref"]),
            task_id=data.get("task_id"),
            deadline_ms=data.get("deadline_ms"),
        )


@dataclass
class ActionReady:
    """
    Message from InferenceRouter to EnvActor with the action to execute.

    EnvActor MUST validate (episode_epoch, step_id) before accepting.
    Actions with mismatched epoch/step_id should be dropped.
    """
    env_id: int
    episode_epoch: int
    step_id: int
    action: ActionSpec
    policy_metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.episode_epoch < 0:
            raise ValueError(f"episode_epoch must be >= 0, got {self.episode_epoch}")
        if self.step_id < 0:
            raise ValueError(f"step_id must be >= 0, got {self.step_id}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "env_id": self.env_id,
            "episode_epoch": self.episode_epoch,
            "step_id": self.step_id,
            "action": self.action.to_dict(),
            "policy_metadata": self.policy_metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActionReady":
        """Deserialize from dictionary."""
        return cls(
            env_id=data["env_id"],
            episode_epoch=data["episode_epoch"],
            step_id=data["step_id"],
            action=ActionSpec.from_dict(data["action"]),
            policy_metadata=data.get("policy_metadata"),
        )


@dataclass
class Transition:
    """
    A single (state, action, next_state, reward) transition.

    Part of a trajectory chunk.
    """
    step_id: int
    obs_ref: ObsRef
    action: ActionSpec
    reward: float
    next_obs_ref: Optional[ObsRef] = None
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        result = {
            "step_id": self.step_id,
            "obs_ref": self.obs_ref.to_dict(),
            "action": self.action.to_dict(),
            "reward": self.reward,
            "info": self.info,
        }
        if self.next_obs_ref is not None:
            result["next_obs_ref"] = self.next_obs_ref.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Transition":
        """Deserialize from dictionary."""
        return cls(
            step_id=data["step_id"],
            obs_ref=ObsRef.from_dict(data["obs_ref"]),
            action=ActionSpec.from_dict(data["action"]),
            reward=data["reward"],
            next_obs_ref=ObsRef.from_dict(data["next_obs_ref"]) if data.get("next_obs_ref") else None,
            info=data.get("info", {}),
        )


@dataclass
class TrajectoryChunk:
    """
    A chunk of trajectory data from an EnvActor.

    Sent to TrainerActor for GRPO grouping.
    """
    env_id: int
    task_id: str
    epoch: int
    transitions: List[Dict[str, Any]]  # List of transition dicts
    is_terminal: bool = False
    total_reward: float = 0.0

    def __post_init__(self):
        if self.epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {self.epoch}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "env_id": self.env_id,
            "task_id": self.task_id,
            "epoch": self.epoch,
            "transitions": self.transitions,
            "is_terminal": self.is_terminal,
            "total_reward": self.total_reward,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrajectoryChunk":
        """Deserialize from dictionary."""
        return cls(
            env_id=data["env_id"],
            task_id=data["task_id"],
            epoch=data["epoch"],
            transitions=data["transitions"],
            is_terminal=data.get("is_terminal", False),
            total_reward=data.get("total_reward", 0.0),
        )


@dataclass
class EnvError:
    """
    Error report from EnvActor to EnvMaster.

    Used for node health tracking and flap detection.
    """
    env_id: int
    node_id: str
    reason: str
    counters: Dict[str, int] = field(default_factory=dict)
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "env_id": self.env_id,
            "node_id": self.node_id,
            "reason": self.reason,
            "counters": self.counters,
            "timestamp_ms": self.timestamp_ms,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EnvError":
        """Deserialize from dictionary."""
        return cls(
            env_id=data["env_id"],
            node_id=data["node_id"],
            reason=data["reason"],
            counters=data.get("counters", {}),
            timestamp_ms=data.get("timestamp_ms", int(time.time() * 1000)),
        )


@dataclass
class StartEpisode:
    """
    Message from EnvMaster to EnvActor to start a new episode.
    """
    task_id: str
    task_payload: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "task_id": self.task_id,
            "task_payload": self.task_payload,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StartEpisode":
        """Deserialize from dictionary."""
        return cls(
            task_id=data["task_id"],
            task_payload=data["task_payload"],
        )


@dataclass
class WorkerReady:
    """
    Message from EnvActor to EnvMaster indicating worker is ready for new task.

    Includes optional episode statistics for scheduler feedback:
    - steps: Number of steps taken in the completed episode
    - duration_s: Episode duration in seconds
    """
    env_id: int
    previous_task_id: Optional[str] = None
    outcome: Optional[str] = None  # "success", "timeout", "error"
    steps: Optional[int] = None  # Steps taken in completed episode
    duration_s: Optional[float] = None  # Episode duration in seconds

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "env_id": self.env_id,
            "previous_task_id": self.previous_task_id,
            "outcome": self.outcome,
            "steps": self.steps,
            "duration_s": self.duration_s,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkerReady":
        """Deserialize from dictionary."""
        return cls(
            env_id=data["env_id"],
            previous_task_id=data.get("previous_task_id"),
            outcome=data.get("outcome"),
            steps=data.get("steps"),
            duration_s=data.get("duration_s"),
        )
