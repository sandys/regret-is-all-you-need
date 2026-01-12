"""
Unit tests for rollout message types.

Tests serialization roundtrip, validation, and all message dataclasses
per ROLLOUT.md v8 spec.
"""

import json
import time
import pytest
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


class TestActionType:
    """Tests for ActionType enum."""

    def test_all_action_types_exist(self):
        """All required action types are defined."""
        required_types = ["click", "type", "scroll", "navigate", "finish", "abort", "noop"]
        for action_type in required_types:
            assert hasattr(ActionType, action_type.upper())
            assert ActionType(action_type).value == action_type

    def test_action_type_is_string_enum(self):
        """ActionType values are strings (for JSON serialization)."""
        for action_type in ActionType:
            assert isinstance(action_type.value, str)


class TestActionSpec:
    """Tests for ActionSpec dataclass."""

    def test_action_spec_serialization_roundtrip(self):
        """ActionSpec → dict → ActionSpec preserves all fields."""
        spec = ActionSpec(
            type=ActionType.CLICK,
            x=100,
            y=200,
            text="hello",
            direction="up",
            amount=50,
            url="http://example.com",
            metadata={"key": "value"},
        )
        d = spec.to_dict()
        restored = ActionSpec.from_dict(d)

        assert restored.type == spec.type
        assert restored.x == spec.x
        assert restored.y == spec.y
        assert restored.text == spec.text
        assert restored.direction == spec.direction
        assert restored.amount == spec.amount
        assert restored.url == spec.url
        assert restored.metadata == spec.metadata

    @pytest.mark.parametrize("action_type", list(ActionType))
    def test_all_action_types_serialize(self, action_type):
        """All action types serialize correctly."""
        spec = ActionSpec(type=action_type, x=100, y=200, text="hello")
        d = spec.to_dict()
        restored = ActionSpec.from_dict(d)
        assert restored.type == action_type

    def test_action_spec_string_type_conversion(self):
        """ActionSpec converts string type to enum in __post_init__."""
        spec = ActionSpec(type="click", x=100, y=200)
        assert spec.type == ActionType.CLICK
        assert isinstance(spec.type, ActionType)

    def test_action_spec_minimal_fields(self):
        """ActionSpec works with only required field (type)."""
        spec = ActionSpec(type=ActionType.NOOP)
        d = spec.to_dict()
        assert d["type"] == "noop"
        assert "x" not in d  # Optional fields not included if None

        restored = ActionSpec.from_dict(d)
        assert restored.type == ActionType.NOOP
        assert restored.x is None

    def test_action_spec_json_serializable(self):
        """ActionSpec dict is JSON serializable."""
        spec = ActionSpec(
            type=ActionType.CLICK,
            x=100,
            y=200,
            metadata={"nested": {"key": "value"}},
        )
        d = spec.to_dict()
        json_str = json.dumps(d)
        parsed = json.loads(json_str)
        assert parsed["type"] == "click"
        assert parsed["x"] == 100


class TestObsRef:
    """Tests for ObsRef dataclass."""

    def test_obs_ref_serialization_roundtrip(self):
        """ObsRef → dict → ObsRef preserves all fields."""
        obs_ref = ObsRef(
            env_id=1,
            episode_epoch=5,
            step_id=10,
            screenshot_path="/tmp/ss.webp",
            url="http://localhost:8000",
            signals={"console_errors": 0, "js_exceptions": []},
            timestamp_ms=1234567890,
            dom_ref="dom_snapshot_abc123",
        )
        d = obs_ref.to_dict()
        restored = ObsRef.from_dict(d)

        assert restored.env_id == obs_ref.env_id
        assert restored.episode_epoch == obs_ref.episode_epoch
        assert restored.step_id == obs_ref.step_id
        assert restored.screenshot_path == obs_ref.screenshot_path
        assert restored.url == obs_ref.url
        assert restored.signals == obs_ref.signals
        assert restored.timestamp_ms == obs_ref.timestamp_ms
        assert restored.dom_ref == obs_ref.dom_ref

    def test_obs_ref_default_timestamp(self):
        """ObsRef uses current time if timestamp_ms not provided."""
        before = int(time.time() * 1000)
        obs_ref = ObsRef(
            env_id=1,
            episode_epoch=0,
            step_id=0,
            screenshot_path="/tmp/ss.webp",
            url="http://localhost",
        )
        after = int(time.time() * 1000)

        assert before <= obs_ref.timestamp_ms <= after

    def test_obs_ref_default_signals(self):
        """ObsRef uses empty dict for signals if not provided."""
        obs_ref = ObsRef(
            env_id=1,
            episode_epoch=0,
            step_id=0,
            screenshot_path="/tmp/ss.webp",
            url="http://localhost",
        )
        assert obs_ref.signals == {}

    def test_obs_ref_negative_epoch_raises(self):
        """ObsRef rejects negative episode_epoch."""
        with pytest.raises(ValueError, match="episode_epoch must be >= 0"):
            ObsRef(
                env_id=1,
                episode_epoch=-1,
                step_id=0,
                screenshot_path="/tmp/ss.webp",
                url="http://localhost",
            )

    def test_obs_ref_negative_step_id_raises(self):
        """ObsRef rejects negative step_id."""
        with pytest.raises(ValueError, match="step_id must be >= 0"):
            ObsRef(
                env_id=1,
                episode_epoch=0,
                step_id=-1,
                screenshot_path="/tmp/ss.webp",
                url="http://localhost",
            )

    def test_obs_ref_json_serializable(self):
        """ObsRef dict is JSON serializable."""
        obs_ref = ObsRef(
            env_id=1,
            episode_epoch=5,
            step_id=10,
            screenshot_path="/tmp/ss.webp",
            url="http://localhost:8000",
            signals={"console_errors": 0},
        )
        d = obs_ref.to_dict()
        json_str = json.dumps(d)
        parsed = json.loads(json_str)
        assert parsed["env_id"] == 1
        assert parsed["episode_epoch"] == 5


class TestObsReady:
    """Tests for ObsReady message."""

    def create_obs_ref(self, env_id=1, epoch=0, step_id=0):
        """Helper to create ObsRef."""
        return ObsRef(
            env_id=env_id,
            episode_epoch=epoch,
            step_id=step_id,
            screenshot_path="/tmp/ss.webp",
            url="http://localhost",
        )

    def test_obs_ready_serialization_roundtrip(self):
        """ObsReady → dict → ObsReady preserves all fields."""
        obs_ref = self.create_obs_ref(env_id=1, epoch=5, step_id=10)
        obs_ready = ObsReady(
            env_id=1,
            episode_epoch=5,
            step_id=10,
            obs_ref=obs_ref,
            task_id="task_123",
            deadline_ms=1000,
        )
        d = obs_ready.to_dict()
        restored = ObsReady.from_dict(d)

        assert restored.env_id == obs_ready.env_id
        assert restored.episode_epoch == obs_ready.episode_epoch
        assert restored.step_id == obs_ready.step_id
        assert restored.obs_ref.screenshot_path == obs_ready.obs_ref.screenshot_path
        assert restored.task_id == obs_ready.task_id
        assert restored.deadline_ms == obs_ready.deadline_ms

    def test_obs_ready_negative_epoch_raises(self):
        """ObsReady rejects negative episode_epoch."""
        obs_ref = self.create_obs_ref()
        with pytest.raises(ValueError, match="episode_epoch must be >= 0"):
            ObsReady(
                env_id=1,
                episode_epoch=-1,
                step_id=0,
                obs_ref=obs_ref,
            )

    def test_obs_ready_negative_step_id_raises(self):
        """ObsReady rejects negative step_id."""
        obs_ref = self.create_obs_ref()
        with pytest.raises(ValueError, match="step_id must be >= 0"):
            ObsReady(
                env_id=1,
                episode_epoch=0,
                step_id=-1,
                obs_ref=obs_ref,
            )

    def test_obs_ready_optional_fields(self):
        """ObsReady works without optional fields."""
        obs_ref = self.create_obs_ref()
        obs_ready = ObsReady(
            env_id=1,
            episode_epoch=0,
            step_id=0,
            obs_ref=obs_ref,
        )
        assert obs_ready.task_id is None
        assert obs_ready.deadline_ms is None

        d = obs_ready.to_dict()
        restored = ObsReady.from_dict(d)
        assert restored.task_id is None


class TestActionReady:
    """Tests for ActionReady message."""

    def test_action_ready_serialization_roundtrip(self):
        """ActionReady → dict → ActionReady preserves all fields."""
        action = ActionSpec(type=ActionType.CLICK, x=100, y=200)
        action_ready = ActionReady(
            env_id=1,
            episode_epoch=5,
            step_id=10,
            action=action,
            policy_metadata={"confidence": 0.95, "alternatives": []},
        )
        d = action_ready.to_dict()
        restored = ActionReady.from_dict(d)

        assert restored.env_id == action_ready.env_id
        assert restored.episode_epoch == action_ready.episode_epoch
        assert restored.step_id == action_ready.step_id
        assert restored.action.type == action_ready.action.type
        assert restored.action.x == action_ready.action.x
        assert restored.policy_metadata == action_ready.policy_metadata

    def test_action_ready_negative_epoch_raises(self):
        """ActionReady rejects negative episode_epoch."""
        action = ActionSpec(type=ActionType.NOOP)
        with pytest.raises(ValueError, match="episode_epoch must be >= 0"):
            ActionReady(
                env_id=1,
                episode_epoch=-1,
                step_id=0,
                action=action,
            )

    def test_action_ready_negative_step_id_raises(self):
        """ActionReady rejects negative step_id."""
        action = ActionSpec(type=ActionType.NOOP)
        with pytest.raises(ValueError, match="step_id must be >= 0"):
            ActionReady(
                env_id=1,
                episode_epoch=0,
                step_id=-1,
                action=action,
            )

    def test_action_ready_optional_metadata(self):
        """ActionReady works without policy_metadata."""
        action = ActionSpec(type=ActionType.NOOP)
        action_ready = ActionReady(
            env_id=1,
            episode_epoch=0,
            step_id=0,
            action=action,
        )
        assert action_ready.policy_metadata is None


class TestTransition:
    """Tests for Transition dataclass."""

    def create_obs_ref(self, step_id=0):
        """Helper to create ObsRef."""
        return ObsRef(
            env_id=1,
            episode_epoch=0,
            step_id=step_id,
            screenshot_path="/tmp/ss.webp",
            url="http://localhost",
        )

    def test_transition_serialization_roundtrip(self):
        """Transition → dict → Transition preserves all fields."""
        obs_ref = self.create_obs_ref(step_id=5)
        next_obs_ref = self.create_obs_ref(step_id=6)
        action = ActionSpec(type=ActionType.CLICK, x=100, y=200)

        transition = Transition(
            step_id=5,
            obs_ref=obs_ref,
            action=action,
            reward=0.5,
            next_obs_ref=next_obs_ref,
            info={"duration_ms": 150},
        )
        d = transition.to_dict()
        restored = Transition.from_dict(d)

        assert restored.step_id == transition.step_id
        assert restored.obs_ref.step_id == transition.obs_ref.step_id
        assert restored.action.type == transition.action.type
        assert restored.reward == transition.reward
        assert restored.next_obs_ref.step_id == transition.next_obs_ref.step_id
        assert restored.info == transition.info

    def test_transition_without_next_obs(self):
        """Transition works without next_obs_ref (terminal)."""
        obs_ref = self.create_obs_ref()
        action = ActionSpec(type=ActionType.FINISH)

        transition = Transition(
            step_id=10,
            obs_ref=obs_ref,
            action=action,
            reward=1.0,
        )
        d = transition.to_dict()
        assert "next_obs_ref" not in d

        restored = Transition.from_dict(d)
        assert restored.next_obs_ref is None


class TestTrajectoryChunk:
    """Tests for TrajectoryChunk dataclass."""

    def test_trajectory_chunk_serialization_roundtrip(self):
        """TrajectoryChunk → dict → TrajectoryChunk preserves all fields."""
        transitions = [
            {"step_id": 0, "action": "click", "reward": 0.0},
            {"step_id": 1, "action": "type", "reward": 0.1},
        ]
        chunk = TrajectoryChunk(
            env_id=1,
            task_id="task_abc",
            epoch=5,
            transitions=transitions,
            is_terminal=True,
            total_reward=1.5,
        )
        d = chunk.to_dict()
        restored = TrajectoryChunk.from_dict(d)

        assert restored.env_id == chunk.env_id
        assert restored.task_id == chunk.task_id
        assert restored.epoch == chunk.epoch
        assert restored.transitions == chunk.transitions
        assert restored.is_terminal == chunk.is_terminal
        assert restored.total_reward == chunk.total_reward

    def test_trajectory_chunk_terminal_flag(self):
        """TrajectoryChunk is_terminal serializes correctly."""
        chunk_terminal = TrajectoryChunk(
            env_id=1, task_id="task1", epoch=1, transitions=[], is_terminal=True
        )
        chunk_non_terminal = TrajectoryChunk(
            env_id=1, task_id="task1", epoch=1, transitions=[], is_terminal=False
        )

        assert chunk_terminal.to_dict()["is_terminal"] is True
        assert chunk_non_terminal.to_dict()["is_terminal"] is False

    def test_trajectory_chunk_negative_epoch_raises(self):
        """TrajectoryChunk rejects negative epoch."""
        with pytest.raises(ValueError, match="epoch must be >= 0"):
            TrajectoryChunk(
                env_id=1,
                task_id="task1",
                epoch=-1,
                transitions=[],
            )

    def test_trajectory_chunk_default_values(self):
        """TrajectoryChunk uses correct defaults."""
        chunk = TrajectoryChunk(
            env_id=1,
            task_id="task1",
            epoch=0,
            transitions=[],
        )
        assert chunk.is_terminal is False
        assert chunk.total_reward == 0.0


class TestEnvError:
    """Tests for EnvError dataclass."""

    def test_env_error_serialization_roundtrip(self):
        """EnvError → dict → EnvError preserves all fields."""
        error = EnvError(
            env_id=1,
            node_id="node-abc-123",
            reason="cdp_disconnect",
            counters={"cdp_errors": 3, "timeout_errors": 1},
            timestamp_ms=1234567890,
        )
        d = error.to_dict()
        restored = EnvError.from_dict(d)

        assert restored.env_id == error.env_id
        assert restored.node_id == error.node_id
        assert restored.reason == error.reason
        assert restored.counters == error.counters
        assert restored.timestamp_ms == error.timestamp_ms

    def test_env_error_default_timestamp(self):
        """EnvError uses current time if timestamp_ms not provided."""
        before = int(time.time() * 1000)
        error = EnvError(
            env_id=1,
            node_id="node-123",
            reason="test_error",
        )
        after = int(time.time() * 1000)

        assert before <= error.timestamp_ms <= after

    def test_env_error_default_counters(self):
        """EnvError uses empty dict for counters if not provided."""
        error = EnvError(
            env_id=1,
            node_id="node-123",
            reason="test_error",
        )
        assert error.counters == {}


class TestStartEpisode:
    """Tests for StartEpisode message."""

    def test_start_episode_serialization_roundtrip(self):
        """StartEpisode → dict → StartEpisode preserves all fields."""
        start = StartEpisode(
            task_id="task_xyz",
            task_payload={
                "url": "http://localhost:8000",
                "reference_html_path": "/tasks/task1/reference.html",
                "timeout_s": 600,
            },
        )
        d = start.to_dict()
        restored = StartEpisode.from_dict(d)

        assert restored.task_id == start.task_id
        assert restored.task_payload == start.task_payload


class TestWorkerReady:
    """Tests for WorkerReady message."""

    def test_worker_ready_serialization_roundtrip(self):
        """WorkerReady → dict → WorkerReady preserves all fields."""
        ready = WorkerReady(
            env_id=1,
            previous_task_id="task_old",
            outcome="success",
        )
        d = ready.to_dict()
        restored = WorkerReady.from_dict(d)

        assert restored.env_id == ready.env_id
        assert restored.previous_task_id == ready.previous_task_id
        assert restored.outcome == ready.outcome

    def test_worker_ready_optional_fields(self):
        """WorkerReady works without optional fields."""
        ready = WorkerReady(env_id=1)
        assert ready.previous_task_id is None
        assert ready.outcome is None

        d = ready.to_dict()
        restored = WorkerReady.from_dict(d)
        assert restored.previous_task_id is None

    def test_worker_ready_outcome_values(self):
        """WorkerReady accepts expected outcome values."""
        for outcome in ["success", "timeout", "error", None]:
            ready = WorkerReady(env_id=1, outcome=outcome)
            assert ready.outcome == outcome


class TestJSONSerializability:
    """Tests that all messages produce valid JSON."""

    def test_all_messages_json_serializable(self):
        """All message types produce JSON-serializable dicts."""
        obs_ref = ObsRef(
            env_id=1, episode_epoch=0, step_id=0,
            screenshot_path="/tmp/ss.webp", url="http://localhost",
        )
        action = ActionSpec(type=ActionType.CLICK, x=100, y=200)

        messages = [
            ActionSpec(type=ActionType.NOOP),
            obs_ref,
            ObsReady(env_id=1, episode_epoch=0, step_id=0, obs_ref=obs_ref),
            ActionReady(env_id=1, episode_epoch=0, step_id=0, action=action),
            Transition(step_id=0, obs_ref=obs_ref, action=action, reward=0.5),
            TrajectoryChunk(env_id=1, task_id="t1", epoch=0, transitions=[]),
            EnvError(env_id=1, node_id="n1", reason="test"),
            StartEpisode(task_id="t1", task_payload={}),
            WorkerReady(env_id=1),
        ]

        for msg in messages:
            d = msg.to_dict()
            json_str = json.dumps(d)  # Should not raise
            parsed = json.loads(json_str)
            assert isinstance(parsed, dict)


class TestEpochStepIdValidation:
    """Tests epoch/step_id validation across all relevant messages."""

    def test_all_epoch_step_validations(self):
        """All messages with epoch/step_id validate correctly."""
        obs_ref = ObsRef(
            env_id=1, episode_epoch=0, step_id=0,
            screenshot_path="/tmp/ss.webp", url="http://localhost",
        )
        action = ActionSpec(type=ActionType.NOOP)

        # Test negative epoch
        with pytest.raises(ValueError, match="epoch"):
            ObsRef(env_id=1, episode_epoch=-1, step_id=0,
                   screenshot_path="/tmp/ss.webp", url="http://localhost")

        with pytest.raises(ValueError, match="epoch"):
            ObsReady(env_id=1, episode_epoch=-1, step_id=0, obs_ref=obs_ref)

        with pytest.raises(ValueError, match="epoch"):
            ActionReady(env_id=1, episode_epoch=-1, step_id=0, action=action)

        with pytest.raises(ValueError, match="epoch"):
            TrajectoryChunk(env_id=1, task_id="t1", epoch=-1, transitions=[])

        # Test negative step_id
        with pytest.raises(ValueError, match="step_id"):
            ObsRef(env_id=1, episode_epoch=0, step_id=-1,
                   screenshot_path="/tmp/ss.webp", url="http://localhost")

        with pytest.raises(ValueError, match="step_id"):
            ObsReady(env_id=1, episode_epoch=0, step_id=-1, obs_ref=obs_ref)

        with pytest.raises(ValueError, match="step_id"):
            ActionReady(env_id=1, episode_epoch=0, step_id=-1, action=action)

    def test_zero_values_accepted(self):
        """epoch=0 and step_id=0 are valid."""
        obs_ref = ObsRef(
            env_id=0, episode_epoch=0, step_id=0,
            screenshot_path="/tmp/ss.webp", url="http://localhost",
        )
        assert obs_ref.episode_epoch == 0
        assert obs_ref.step_id == 0

        chunk = TrajectoryChunk(env_id=0, task_id="t1", epoch=0, transitions=[])
        assert chunk.epoch == 0
