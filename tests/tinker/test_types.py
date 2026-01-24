"""Tests for Tinker type definitions."""

import pytest

from w8_rl.tinker.types import (
    Action,
    StopCondition,
    StepResult,
    Transition,
    Trajectory,
    TaskPayload,
    TokensWithLogprobs,
)


class TestStopCondition:
    """Tests for StopCondition dataclass."""

    def test_default_values(self):
        """Test default values are set correctly."""
        stop = StopCondition()
        assert stop.max_tokens == 512
        assert stop.stop_sequences == []
        assert stop.include_stop_sequence is True

    def test_custom_values(self):
        """Test custom values are preserved."""
        stop = StopCondition(
            max_tokens=2048,
            stop_sequences=["</action>", "\n\n"],
            include_stop_sequence=False,
        )
        assert stop.max_tokens == 2048
        assert stop.stop_sequences == ["</action>", "\n\n"]
        assert stop.include_stop_sequence is False


class TestTokensWithLogprobs:
    """Tests for TokensWithLogprobs dataclass."""

    def test_creation(self):
        """Test basic creation."""
        tokens = [1, 2, 3, 4]
        logprobs = [-1.0, -0.5, -0.8, -1.2]
        twl = TokensWithLogprobs(tokens=tokens, logprobs=logprobs)
        assert twl.tokens == tokens
        assert twl.logprobs == logprobs


class TestStepResult:
    """Tests for StepResult dataclass."""

    def test_basic_creation(self):
        """Test basic creation with required fields."""
        result = StepResult(
            reward=0.5,
            episode_done=False,
            next_observation={"mock": True},
            next_stop_condition=StopCondition(),
        )
        assert result.reward == 0.5
        assert result.episode_done is False
        assert result.metrics == {}
        assert result.logs == {}

    def test_with_metrics_and_logs(self):
        """Test creation with metrics and logs."""
        result = StepResult(
            reward=1.0,
            episode_done=True,
            next_observation=None,
            next_stop_condition=StopCondition(),
            metrics={"step_time_ms": 100},
            logs={"action_preview": "test"},
        )
        assert result.metrics["step_time_ms"] == 100
        assert result.logs["action_preview"] == "test"


class TestTransition:
    """Tests for Transition dataclass."""

    def test_creation(self):
        """Test basic creation."""
        transition = Transition(
            ob={"tokens": [1, 2, 3]},
            ac=TokensWithLogprobs(tokens=[4, 5], logprobs=[-1.0, -0.5]),
            reward=0.7,
            episode_done=False,
        )
        assert transition.ob == {"tokens": [1, 2, 3]}
        assert transition.reward == 0.7
        assert transition.episode_done is False


class TestTrajectory:
    """Tests for Trajectory dataclass."""

    def test_creation(self):
        """Test basic creation."""
        transitions = [
            Transition(
                ob={"tokens": [1]},
                ac=TokensWithLogprobs(tokens=[2], logprobs=[-1.0]),
                reward=0.5,
                episode_done=False,
            ),
            Transition(
                ob={"tokens": [3]},
                ac=TokensWithLogprobs(tokens=[4], logprobs=[-0.5]),
                reward=1.0,
                episode_done=True,
            ),
        ]
        trajectory = Trajectory(
            transitions=transitions,
            final_ob={"tokens": [5]},
        )
        assert len(trajectory.transitions) == 2
        assert trajectory.final_ob == {"tokens": [5]}


class TestTaskPayload:
    """Tests for TaskPayload dataclass."""

    def test_creation(self):
        """Test basic creation."""
        payload = TaskPayload(
            task_type="design2code",
            instance_id="design2code_0000",
            problem_statement="Generate HTML",
            reference_image="/path/to/image.png",
        )
        assert payload.task_type == "design2code"
        assert payload.instance_id == "design2code_0000"
        assert payload.max_steps == 1

    def test_to_dict(self):
        """Test conversion to dict."""
        payload = TaskPayload(
            task_type="design2code",
            instance_id="design2code_0001",
            problem_statement="Test",
            reference_image="/img.png",
        )
        d = payload.to_dict()
        assert d["task_type"] == "design2code"
        assert d["instance_id"] == "design2code_0001"
        assert d["task_id"] == "design2code_0001"
        assert d["reference_image"] == "/img.png"

    def test_from_dict(self):
        """Test creation from dict."""
        d = {
            "task_type": "design2code",
            "instance_id": "design2code_0002",
            "problem_statement": "Test",
            "reference_image": "/img.png",
        }
        payload = TaskPayload.from_dict(d)
        assert payload.task_type == "design2code"
        assert payload.instance_id == "design2code_0002"
