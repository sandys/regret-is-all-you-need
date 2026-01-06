"""
Trajectory data structures for collecting agent interaction traces.

These trajectories are used for supervised fine-tuning (SFT).
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryStep:
    """
    A single step in an agent trajectory.

    Contains the observation, action, and rewards for one step.
    """

    # Step number (0-indexed)
    step: int

    # What the agent observed
    observation: Dict[str, Any] = field(default_factory=dict)

    # Agent's reasoning/thought (for chain-of-thought)
    thought: str = ""

    # The action taken
    action: Dict[str, Any] = field(default_factory=dict)

    # Rewards received after this action
    test_reward: float = 0.0
    visual_reward: float = 0.0
    composite_reward: float = 0.0

    # ChromiumRL rewards (WootzApp custom CDP domain)
    chromiumrl_layout: float = 0.0      # Per-element layout timing improvement
    chromiumrl_cls: float = 0.0         # CLS attribution improvement
    chromiumrl_compositor: float = 0.0  # GPU compositor efficiency
    chromiumrl_touch: float = 0.0       # Touch event handling fidelity

    # Semantic rewards (accessibility tree comparison)
    semantic_role_distribution: float = 0.0  # Role type similarity
    semantic_text_content: float = 0.0       # Text content similarity
    semantic_interactive: float = 0.0        # Interactive element matching
    semantic_landmarks: float = 0.0          # Landmark coverage
    semantic_hierarchical: float = 0.0       # Hierarchical structure
    semantic_form_state: float = 0.0         # Form element states
    semantic_total: float = 0.0              # Combined semantic score

    # Patch similarity (Meta SWE-RL)
    patch_similarity: float = 0.0            # Agent diff vs gold patch similarity
    patch_file_similarities: Dict[str, float] = field(default_factory=dict)

    # Timing
    duration_seconds: float = 0.0

    # Any additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert step to dictionary for serialization."""
        return {
            "step": self.step,
            "observation": self.observation,
            "thought": self.thought,
            "action": self.action,
            "test_reward": self.test_reward,
            "visual_reward": self.visual_reward,
            "composite_reward": self.composite_reward,
            "chromiumrl_layout": self.chromiumrl_layout,
            "chromiumrl_cls": self.chromiumrl_cls,
            "chromiumrl_compositor": self.chromiumrl_compositor,
            "chromiumrl_touch": self.chromiumrl_touch,
            "semantic_role_distribution": self.semantic_role_distribution,
            "semantic_text_content": self.semantic_text_content,
            "semantic_interactive": self.semantic_interactive,
            "semantic_landmarks": self.semantic_landmarks,
            "semantic_hierarchical": self.semantic_hierarchical,
            "semantic_form_state": self.semantic_form_state,
            "semantic_total": self.semantic_total,
            "patch_similarity": self.patch_similarity,
            "patch_file_similarities": self.patch_file_similarities,
            "duration_seconds": self.duration_seconds,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrajectoryStep":
        """Create step from dictionary."""
        return cls(
            step=data["step"],
            observation=data.get("observation", {}),
            thought=data.get("thought", ""),
            action=data.get("action", {}),
            test_reward=data.get("test_reward", 0.0),
            visual_reward=data.get("visual_reward", 0.0),
            composite_reward=data.get("composite_reward", 0.0),
            chromiumrl_layout=data.get("chromiumrl_layout", 0.0),
            chromiumrl_cls=data.get("chromiumrl_cls", 0.0),
            chromiumrl_compositor=data.get("chromiumrl_compositor", 0.0),
            chromiumrl_touch=data.get("chromiumrl_touch", 0.0),
            semantic_role_distribution=data.get("semantic_role_distribution", 0.0),
            semantic_text_content=data.get("semantic_text_content", 0.0),
            semantic_interactive=data.get("semantic_interactive", 0.0),
            semantic_landmarks=data.get("semantic_landmarks", 0.0),
            semantic_hierarchical=data.get("semantic_hierarchical", 0.0),
            semantic_form_state=data.get("semantic_form_state", 0.0),
            semantic_total=data.get("semantic_total", 0.0),
            patch_similarity=data.get("patch_similarity", 0.0),
            patch_file_similarities=data.get("patch_file_similarities", {}),
            duration_seconds=data.get("duration_seconds", 0.0),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Trajectory:
    """
    A complete agent trajectory for a task.

    Contains all steps, rewards, and metadata for one attempt
    at solving a code-fixing task.
    """

    # Task information
    instance_id: str
    problem_statement: str = ""

    # Steps taken
    steps: List[TrajectoryStep] = field(default_factory=list)

    # Final outcome
    success: bool = False
    total_steps: int = 0
    total_duration_seconds: float = 0.0

    # Final rewards
    final_test_reward: float = 0.0
    final_visual_reward: float = 0.0
    final_composite_reward: float = 0.0
    final_patch_similarity: float = 0.0

    # Gold reference
    gold_screenshot: Optional[str] = None  # Base64 encoded

    # Metadata
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    agent_name: str = "gemini"
    agent_model: str = "gemini-2.5-pro"
    error: Optional[str] = None

    def add_step(
        self,
        observation: Dict[str, Any],
        action: Dict[str, Any],
        thought: str = "",
        metadata: Optional[Dict] = None,
    ) -> TrajectoryStep:
        """
        Add a step to the trajectory.

        Args:
            observation: What the agent observed
            action: Action taken by the agent
            thought: Agent's reasoning
            metadata: Additional metadata

        Returns:
            The created TrajectoryStep
        """
        step = TrajectoryStep(
            step=len(self.steps),
            observation=observation,
            thought=thought,
            action=action,
            metadata=metadata or {},
        )
        self.steps.append(step)
        self.total_steps = len(self.steps)
        return step

    def add_reward(
        self,
        step_index: int,
        test_reward: float = 0.0,
        visual_reward: float = 0.0,
        composite_reward: float = 0.0,
        chromiumrl_layout: float = 0.0,
        chromiumrl_cls: float = 0.0,
        chromiumrl_compositor: float = 0.0,
        chromiumrl_touch: float = 0.0,
        # Semantic rewards
        semantic_role_distribution: float = 0.0,
        semantic_text_content: float = 0.0,
        semantic_interactive: float = 0.0,
        semantic_landmarks: float = 0.0,
        semantic_hierarchical: float = 0.0,
        semantic_form_state: float = 0.0,
        semantic_total: float = 0.0,
        # Patch similarity (Meta SWE-RL)
        patch_similarity: float = 0.0,
        patch_file_similarities: Optional[Dict[str, float]] = None,
    ):
        """
        Add rewards to a step.

        Args:
            step_index: Index of the step to update
            test_reward: Test pass rate reward
            visual_reward: Visual similarity reward
            composite_reward: Combined reward
            chromiumrl_layout: ChromiumRL layout timing reward
            chromiumrl_cls: ChromiumRL CLS attribution reward
            chromiumrl_compositor: ChromiumRL compositor efficiency reward
            chromiumrl_touch: ChromiumRL touch fidelity reward
            semantic_*: Semantic reward signals from accessibility tree comparison
            patch_similarity: Patch similarity reward (Meta SWE-RL)
            patch_file_similarities: Per-file similarity breakdown
        """
        if 0 <= step_index < len(self.steps):
            self.steps[step_index].test_reward = test_reward
            self.steps[step_index].visual_reward = visual_reward
            self.steps[step_index].composite_reward = composite_reward
            self.steps[step_index].chromiumrl_layout = chromiumrl_layout
            self.steps[step_index].chromiumrl_cls = chromiumrl_cls
            self.steps[step_index].chromiumrl_compositor = chromiumrl_compositor
            self.steps[step_index].chromiumrl_touch = chromiumrl_touch
            self.steps[step_index].semantic_role_distribution = semantic_role_distribution
            self.steps[step_index].semantic_text_content = semantic_text_content
            self.steps[step_index].semantic_interactive = semantic_interactive
            self.steps[step_index].semantic_landmarks = semantic_landmarks
            self.steps[step_index].semantic_hierarchical = semantic_hierarchical
            self.steps[step_index].semantic_form_state = semantic_form_state
            self.steps[step_index].semantic_total = semantic_total
            self.steps[step_index].patch_similarity = patch_similarity
            self.steps[step_index].patch_file_similarities = patch_file_similarities or {}

        # Update final rewards
        self.final_test_reward = test_reward
        self.final_visual_reward = visual_reward
        self.final_composite_reward = composite_reward
        self.final_patch_similarity = patch_similarity

    def start(self):
        """Mark the trajectory as started."""
        self.started_at = datetime.utcnow().isoformat()

    def complete(self, success: bool, error: Optional[str] = None):
        """
        Mark the trajectory as completed.

        Args:
            success: Whether the task was solved
            error: Optional error message if failed
        """
        self.completed_at = datetime.utcnow().isoformat()
        self.success = success
        self.error = error

        # Calculate total duration
        if self.started_at:
            start = datetime.fromisoformat(self.started_at)
            end = datetime.fromisoformat(self.completed_at)
            self.total_duration_seconds = (end - start).total_seconds()

    def to_dict(self) -> dict:
        """Convert trajectory to dictionary for serialization."""
        return {
            "instance_id": self.instance_id,
            "problem_statement": self.problem_statement,
            "steps": [step.to_dict() for step in self.steps],
            "success": self.success,
            "total_steps": self.total_steps,
            "total_duration_seconds": self.total_duration_seconds,
            "final_test_reward": self.final_test_reward,
            "final_visual_reward": self.final_visual_reward,
            "final_composite_reward": self.final_composite_reward,
            "final_patch_similarity": self.final_patch_similarity,
            "gold_screenshot": self.gold_screenshot,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "agent_name": self.agent_name,
            "agent_model": self.agent_model,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Trajectory":
        """Create trajectory from dictionary."""
        trajectory = cls(
            instance_id=data["instance_id"],
            problem_statement=data.get("problem_statement", ""),
            success=data.get("success", False),
            total_steps=data.get("total_steps", 0),
            total_duration_seconds=data.get("total_duration_seconds", 0.0),
            final_test_reward=data.get("final_test_reward", 0.0),
            final_visual_reward=data.get("final_visual_reward", 0.0),
            final_composite_reward=data.get("final_composite_reward", 0.0),
            final_patch_similarity=data.get("final_patch_similarity", 0.0),
            gold_screenshot=data.get("gold_screenshot"),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            agent_name=data.get("agent_name", "gemini"),
            agent_model=data.get("agent_model", "gemini-2.5-pro"),
            error=data.get("error"),
        )
        trajectory.steps = [
            TrajectoryStep.from_dict(step) for step in data.get("steps", [])
        ]
        return trajectory

    def save(self, path: str):
        """
        Save trajectory to JSON file.

        Args:
            path: Path to save to
        """
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

        logger.info(f"Saved trajectory to {path}")

    @classmethod
    def load(cls, path: str) -> "Trajectory":
        """
        Load trajectory from JSON file.

        Args:
            path: Path to load from

        Returns:
            Trajectory object
        """
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def to_sft_format(self) -> List[Dict[str, str]]:
        """
        Convert trajectory to SFT (Supervised Fine-Tuning) format.

        Returns a list of conversation turns suitable for fine-tuning.

        Returns:
            List of {"role": "...", "content": "..."} dictionaries
        """
        messages = []

        # System message with task context
        messages.append({
            "role": "system",
            "content": (
                "You are a software engineer fixing a bug in a frontend application. "
                "Analyze the problem, explore the codebase, and make the necessary changes."
            ),
        })

        # Initial user message with problem statement
        messages.append({
            "role": "user",
            "content": f"Please fix the following issue:\n\n{self.problem_statement}",
        })

        # Convert each step to conversation turns
        for step in self.steps:
            # Agent's thought and action as assistant message
            action_str = json.dumps(step.action, indent=2)
            assistant_content = f"<thought>\n{step.thought}\n</thought>\n\n<action>\n{action_str}\n</action>"
            messages.append({
                "role": "assistant",
                "content": assistant_content,
            })

            # Observation as user message (environment feedback)
            if step.observation:
                obs_str = self._format_observation(step.observation)
                messages.append({
                    "role": "user",
                    "content": f"<observation>\n{obs_str}\n</observation>",
                })

        return messages

    def _format_observation(self, observation: Dict[str, Any]) -> str:
        """Format observation for display."""
        parts = []
        for key, value in observation.items():
            if key == "screenshot":
                parts.append(f"{key}: [base64 image]")
            elif isinstance(value, str) and len(value) > 500:
                parts.append(f"{key}: {value[:500]}...")
            else:
                parts.append(f"{key}: {value}")
        return "\n".join(parts)
