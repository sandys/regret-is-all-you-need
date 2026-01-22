"""
BaseTextEnv interface - SkyRL-compatible text-based environment.

This implements SkyRL's BaseTextEnv interface for text-based RL training,
allowing W8-RL environments to be compatible with SkyRL's training ecosystem.

Reference: https://github.com/NovaSky-AI/SkyRL/blob/main/skyrl-gym/skyrl_gym/envs/base_text_env.py

Per SkyRL spec:
- BaseTextEnvStepOutput is a TypedDict (not dataclass)
- ConversationType is List[Message] with role/content keys
- init() accepts ConversationType, not str
- Environments have turns, max_turns, get_metrics()
- Tool groups are supported via init_tool_groups() (stub in Phase 1)
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, TypedDict


# SkyRL ConversationType: OpenAI-style message format
class Message(TypedDict):
    """Single message in a conversation."""
    role: str       # "user", "assistant", or "system"
    content: str    # Message content


# Type alias for conversation
ConversationType = List[Message]


class BaseTextEnvStepOutput(TypedDict, total=False):
    """
    Output from a single environment step.

    Per SkyRL spec: This is a TypedDict (not dataclass).
    Uses dict access (result["observations"]) not attribute access.

    Required fields:
        observations: ConversationType - OpenAI-style message list
        reward: float - Scalar reward
        done: bool - Episode termination flag

    Optional fields:
        metadata: Dict[str, Any] - Additional info
        postprocessed_action: Optional[str] - Parsed/normalized action
    """
    observations: ConversationType      # REQUIRED
    reward: float                       # REQUIRED
    done: bool                          # REQUIRED
    metadata: Dict[str, Any]            # Optional
    postprocessed_action: Optional[str] # Optional


class BaseTextEnv(ABC):
    """
    Abstract base class for text-based RL environments.

    Per SkyRL spec, environments must:
    - Accept ConversationType in init() (not str)
    - Return BaseTextEnvStepOutput from step()
    - Track turns and max_turns
    - Provide get_metrics() and aggregate_metrics()
    - Support tool groups via init_tool_groups()

    Usage:
        env = MyTextEnv()
        prompt_conv, meta = env.init([{"role": "user", "content": "Problem: ..."}])

        while True:
            action = model.generate(prompt_conv)
            result = env.step(action)
            if result["done"]:
                break
            prompt_conv = result["observations"]

        env.close()
    """

    def __init__(self):
        """Initialize environment with required SkyRL attributes."""
        # Turn tracking (per SkyRL spec)
        self.turns: int = 0
        self.max_turns: int = 30

        # Tool groups (stub - NOT SUPPORTED in Phase 1)
        self.tool_groups: List[Any] = []
        self.tool_to_toolgroup: Dict[str, Any] = {}

    @abstractmethod
    def init(self, prompt: ConversationType) -> Tuple[ConversationType, Dict[str, Any]]:
        """
        Initialize the environment for a new episode.

        Per SkyRL spec: Accepts ConversationType (not str).

        Args:
            prompt: Initial conversation (ConversationType = List[Message])
                   Example: [{"role": "user", "content": "Fix this bug: ..."}]

        Returns:
            Tuple of (initial_conversation, metadata)
            - initial_conversation: ConversationType with system/user messages
            - metadata: Dict with instance_id, repo, etc.
        """
        pass

    @abstractmethod
    def step(self, action: str) -> BaseTextEnvStepOutput:
        """
        Execute an action in the environment.

        Args:
            action: The LLM's output containing thought and action

        Returns:
            BaseTextEnvStepOutput (TypedDict) with:
            - observations: ConversationType (result as messages)
            - reward: float (only non-zero on done=True per SkyRL convention)
            - done: bool (whether episode has ended)
            - metadata: Dict (turn count, action type, reward breakdown)
            - postprocessed_action: Optional[str] (parsed action)
        """
        pass

    @abstractmethod
    def close(self):
        """Clean up environment resources."""
        pass

    def init_tool_groups(self, tool_groups: List[Any] = []) -> None:
        """
        Initialize tool groups for the environment.

        Per SkyRL spec: Environments can define tool groups for
        structured tool calling.

        NOTE: Tool groups are NOT SUPPORTED in W8-RL Phase 1.
        W8-RL uses <action>...</action> tag parsing instead.
        This method exists for interface compatibility.

        Args:
            tool_groups: List of tool group objects (ignored in Phase 1)
        """
        # Stub implementation - tool groups not supported in Phase 1
        self.tool_groups = tool_groups
        self.tool_to_toolgroup = {}
        for tool_group in self.tool_groups:
            if hasattr(tool_group, "get_tool_to_group_mapping"):
                self.tool_to_toolgroup.update(tool_group.get_tool_to_group_mapping())

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get metrics for this episode.

        Per SkyRL spec: Returns dict with turns, max_turns, etc.

        Returns:
            Dict with episode metrics
        """
        return {
            "turns": self.turns,
            "max_turns": self.max_turns,
        }

    @staticmethod
    def aggregate_metrics(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Aggregate metrics across multiple episodes.

        Per SkyRL spec: Static method for batch aggregation.

        Args:
            metrics_list: List of metrics dicts from get_metrics()

        Returns:
            Aggregated metrics dict
        """
        if not metrics_list:
            return {}

        total_turns = sum(m.get("turns", 0) for m in metrics_list)
        avg_turns = total_turns / len(metrics_list)
        max_turns_reached = sum(
            1 for m in metrics_list
            if m.get("turns", 0) >= m.get("max_turns", float("inf"))
        )

        return {
            "total_episodes": len(metrics_list),
            "total_turns": total_turns,
            "avg_turns": avg_turns,
            "max_turns_reached": max_turns_reached,
        }

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close()
        return False
