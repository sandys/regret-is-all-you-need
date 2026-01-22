"""
Tests for SkyRL BaseTextEnv interface.

Verifies interface contract compliance with SkyRL spec.
"""

import pytest
from dataclasses import is_dataclass
from typing import get_type_hints

from w8_rl.skyrl.env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
    Message,
)


class TestBaseTextEnvStepOutput:
    """Tests for BaseTextEnvStepOutput TypedDict."""

    def test_is_typeddict_not_dataclass(self):
        """BaseTextEnvStepOutput must be TypedDict, not dataclass."""
        # TypedDict is a subclass of dict
        assert not is_dataclass(BaseTextEnvStepOutput)

        # Create instance - TypedDict instances are dicts
        result = BaseTextEnvStepOutput(
            observations=[],
            reward=0.0,
            done=False,
        )
        assert isinstance(result, dict)

    def test_has_required_fields(self):
        """BaseTextEnvStepOutput has required fields."""
        hints = get_type_hints(BaseTextEnvStepOutput)
        assert "observations" in hints
        assert "reward" in hints
        assert "done" in hints

    def test_has_optional_fields(self):
        """BaseTextEnvStepOutput has optional fields."""
        hints = get_type_hints(BaseTextEnvStepOutput)
        assert "metadata" in hints
        assert "postprocessed_action" in hints

    def test_dict_access(self):
        """TypedDict uses dict access, not attribute access."""
        result = BaseTextEnvStepOutput(
            observations=[{"role": "user", "content": "test"}],
            reward=0.5,
            done=True,
            metadata={"turn": 1},
        )

        # Dict access works
        assert result["observations"] == [{"role": "user", "content": "test"}]
        assert result["reward"] == 0.5
        assert result["done"] is True
        assert result["metadata"]["turn"] == 1


class TestConversationType:
    """Tests for ConversationType format."""

    def test_conversation_is_list_of_messages(self):
        """ConversationType is List[Message]."""
        conv: ConversationType = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        assert isinstance(conv, list)
        assert len(conv) == 2

    def test_message_has_role_and_content(self):
        """Message has role and content keys."""
        msg: Message = {"role": "user", "content": "test"}
        assert msg["role"] == "user"
        assert msg["content"] == "test"


class TestBaseTextEnv:
    """Tests for BaseTextEnv interface."""

    def test_has_init_method(self):
        """BaseTextEnv has init() method."""
        assert hasattr(BaseTextEnv, "init")

    def test_has_step_method(self):
        """BaseTextEnv has step() method."""
        assert hasattr(BaseTextEnv, "step")

    def test_has_close_method(self):
        """BaseTextEnv has close() method."""
        assert hasattr(BaseTextEnv, "close")

    def test_has_get_metrics_method(self):
        """BaseTextEnv has get_metrics() method."""
        assert hasattr(BaseTextEnv, "get_metrics")

    def test_has_aggregate_metrics_method(self):
        """BaseTextEnv has aggregate_metrics() method."""
        assert hasattr(BaseTextEnv, "aggregate_metrics")

    def test_has_init_tool_groups_method(self):
        """BaseTextEnv has init_tool_groups() method."""
        assert hasattr(BaseTextEnv, "init_tool_groups")

    def test_has_turns_and_max_turns(self):
        """BaseTextEnv instances have turns and max_turns attributes."""
        # Can't instantiate ABC directly, but can check class
        init_code = BaseTextEnv.__init__.__code__
        # Check that __init__ sets self.turns and self.max_turns
        assert "turns" in init_code.co_names or "turns" in str(init_code.co_consts)

    def test_aggregate_metrics_is_static(self):
        """aggregate_metrics is a static method."""
        # Call without instance
        result = BaseTextEnv.aggregate_metrics([])
        assert result == {}

    def test_aggregate_metrics_aggregates(self):
        """aggregate_metrics properly aggregates metrics."""
        metrics_list = [
            {"turns": 10, "max_turns": 30},
            {"turns": 20, "max_turns": 30},
            {"turns": 30, "max_turns": 30},  # Hit max
        ]

        result = BaseTextEnv.aggregate_metrics(metrics_list)

        assert result["total_episodes"] == 3
        assert result["total_turns"] == 60
        assert result["avg_turns"] == 20.0
        assert result["max_turns_reached"] == 1


class TestConcreteEnv:
    """Test that SWEBenchSkyRLEnv implements BaseTextEnv correctly."""

    def test_swebenchskyrlenv_is_basetextenv(self):
        """SWEBenchSkyRLEnv is a subclass of BaseTextEnv."""
        from w8_rl.skyrl.env import SWEBenchSkyRLEnv
        assert issubclass(SWEBenchSkyRLEnv, BaseTextEnv)

    def test_swebenchopenenv_is_basetextenv(self):
        """SWEBenchOpenEnv is a subclass of BaseTextEnv."""
        from w8_rl.skyrl.env import SWEBenchOpenEnv
        assert issubclass(SWEBenchOpenEnv, BaseTextEnv)
