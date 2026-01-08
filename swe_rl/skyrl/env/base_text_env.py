"""
BaseTextEnv interface - vendored from OpenEnv framework.

This is a minimal implementation of SkyRL's BaseTextEnv interface,
allowing our environments to be compatible with the broader SkyRL
training ecosystem without requiring the full SkyRL dependency.

Reference: https://github.com/NovaSky-AI/SkyRL/blob/main/skyrl-train/skyrl/env/base_text_env.py
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Union


@dataclass
class BaseTextEnvStepOutput:
    """
    Output from a single environment step.

    Matches SkyRL's BaseTextEnvStepOutput interface.
    """

    observations: Union[str, List[str]] = ""
    reward: float = 0.0
    done: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseTextEnv(ABC):
    """
    Abstract base class for text-based RL environments.

    Matches SkyRL's BaseTextEnv interface for compatibility with
    the SkyRL training framework.

    The interface follows the standard RL pattern:
    1. init() - Reset environment and return initial observation
    2. step() - Execute action and return (observation, reward, done, metadata)
    3. close() - Clean up resources
    """

    @abstractmethod
    def init(self, problem_statement: str) -> Tuple[str, Dict[str, Any]]:
        """
        Initialize the environment for a new episode.

        Args:
            problem_statement: The problem/task description for the agent

        Returns:
            Tuple of (initial_prompt, metadata)
            - initial_prompt: The formatted prompt to send to the LLM
            - metadata: Additional context (instance_id, repo, etc.)
        """
        pass

    @abstractmethod
    def step(self, action: str) -> BaseTextEnvStepOutput:
        """
        Execute an action in the environment.

        Args:
            action: The LLM's output containing thought and action

        Returns:
            BaseTextEnvStepOutput with:
            - observations: Result of the action (command output, file content, etc.)
            - reward: Scalar reward (only non-zero on done=True per SkyRL convention)
            - done: Whether the episode has ended
            - metadata: Additional info (turn count, action type, reward breakdown)
        """
        pass

    @abstractmethod
    def close(self):
        """Clean up environment resources."""
        pass

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close()
        return False
