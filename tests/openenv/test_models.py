"""
Tests for W8-RL OpenEnv models.

Verifies that models use pydantic correctly per OpenEnv spec.
"""

import pytest

from w8_rl.openenv.models import (
    W8RLAction,
    W8RLObservation,
    W8RLStepResult,
    W8RLState,
)


class TestW8RLAction:
    """Tests for W8RLAction model."""

    def test_action_is_pydantic_model(self):
        """W8RLAction must be a pydantic BaseModel."""
        # pydantic v2 has model_dump method
        assert hasattr(W8RLAction, "model_dump")
        assert hasattr(W8RLAction, "model_validate")

    def test_action_required_field(self):
        """type field is required."""
        with pytest.raises(Exception):  # ValidationError
            W8RLAction()

    def test_action_type_only(self):
        """Can create action with just type."""
        action = W8RLAction(type="submit")
        assert action.type == "submit"
        assert action.path is None

    def test_action_read(self):
        """Can create read action."""
        action = W8RLAction(type="read", path="README.md")
        assert action.type == "read"
        assert action.path == "README.md"

    def test_action_search(self):
        """Can create search action."""
        action = W8RLAction(type="search", query="def test_")
        assert action.type == "search"
        assert action.query == "def test_"

    def test_action_edit(self):
        """Can create edit action."""
        action = W8RLAction(type="edit", path="test.py", content="print('hello')")
        assert action.type == "edit"
        assert action.path == "test.py"
        assert action.content == "print('hello')"

    def test_action_exec(self):
        """Can create exec action."""
        action = W8RLAction(type="exec", command="pytest")
        assert action.type == "exec"
        assert action.command == "pytest"

    def test_action_to_dict(self):
        """to_dict() returns only non-None fields."""
        action = W8RLAction(type="read", path="README.md")
        d = action.to_dict()
        assert d == {"type": "read", "path": "README.md"}
        assert "query" not in d
        assert "content" not in d
        assert "command" not in d

    def test_action_to_dict_submit(self):
        """Submit action to_dict() returns minimal dict."""
        action = W8RLAction(type="submit")
        d = action.to_dict()
        assert d == {"type": "submit"}


class TestW8RLObservation:
    """Tests for W8RLObservation model."""

    def test_observation_is_pydantic_model(self):
        """W8RLObservation must be a pydantic BaseModel."""
        assert hasattr(W8RLObservation, "model_dump")

    def test_observation_required_content(self):
        """content field is required."""
        with pytest.raises(Exception):  # ValidationError
            W8RLObservation()

    def test_observation_basic(self):
        """Can create observation with content."""
        obs = W8RLObservation(content="File contents here")
        assert obs.content == "File contents here"
        assert obs.metadata == {}

    def test_observation_with_metadata(self):
        """Can create observation with metadata."""
        obs = W8RLObservation(
            content="Output",
            metadata={"turn": 1, "action_type": "exec"},
        )
        assert obs.content == "Output"
        assert obs.metadata["turn"] == 1


class TestW8RLStepResult:
    """Tests for W8RLStepResult model."""

    def test_stepresult_is_pydantic_model(self):
        """W8RLStepResult must be a pydantic BaseModel."""
        assert hasattr(W8RLStepResult, "model_dump")

    def test_stepresult_has_separate_fields(self):
        """StepResult has observation, reward, done as separate fields."""
        obs = W8RLObservation(content="test")
        result = W8RLStepResult(observation=obs, reward=0.5, done=True)

        assert result.observation.content == "test"
        assert result.reward == 0.5
        assert result.done is True

    def test_stepresult_defaults(self):
        """StepResult has sensible defaults."""
        obs = W8RLObservation(content="test")
        result = W8RLStepResult(observation=obs)

        assert result.reward == 0.0
        assert result.done is False


class TestW8RLState:
    """Tests for W8RLState model."""

    def test_state_is_pydantic_model(self):
        """W8RLState must be a pydantic BaseModel."""
        assert hasattr(W8RLState, "model_dump")

    def test_state_required_fields(self):
        """episode_id and instance_id are required."""
        with pytest.raises(Exception):
            W8RLState()

    def test_state_basic(self):
        """Can create state with required fields."""
        state = W8RLState(
            episode_id="ep-123",
            step_count=5,
            instance_id="django__django-12345",
        )
        assert state.episode_id == "ep-123"
        assert state.step_count == 5
        assert state.instance_id == "django__django-12345"

    def test_state_with_extensions(self):
        """Can create state with W8-RL specific extensions."""
        state = W8RLState(
            episode_id="ep-123",
            step_count=5,
            instance_id="django__django-12345",
            task_url="http://localhost:8000",
            repo="django/django",
            language="python",
        )
        assert state.task_url == "http://localhost:8000"
        assert state.repo == "django/django"
        assert state.language == "python"
