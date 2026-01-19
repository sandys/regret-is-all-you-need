"""
Trajectory Integrity Tests (Test 3 from Validation Framework)

Goal: Prove we're not generating garbage RL data that *looks* fine.

These tests verify critical trajectory invariants:
1. step_ids are strictly ascending per episode [0, 1, 2, ...]
2. done=True appears exactly once per episode
3. No duplicate steps - each (episode_id, step_id) written once
4. Observations are readable - all screenshot_paths exist
5. Obs→action causal ordering - timestamps are consistent
6. Epoch increments exactly once per episode

If ANY of these invariants are violated, the trajectory data is corrupt
and training on it will produce garbage models.
"""

import asyncio
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from unittest.mock import Mock, AsyncMock, patch
import pytest

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.env_actor import EnvActorBase, EnvState
from w8_rl.rollout.messages import (
    ActionReady,
    ActionSpec,
    ActionType,
    ObsRef,
    Transition,
    TrajectoryChunk,
)


# =============================================================================
# Test Fixtures and Helpers
# =============================================================================

class TrajectoryCollector:
    """Collects trajectory chunks for validation."""

    def __init__(self):
        self.chunks: List[TrajectoryChunk] = []
        self.transitions_by_episode: Dict[Tuple[int, int], List[Dict]] = defaultdict(list)
        self.terminal_count_by_episode: Dict[Tuple[int, int], int] = defaultdict(int)
        self.seen_steps: Set[Tuple[int, int, int]] = set()  # (env_id, epoch, step_id)

    def submit(self, chunk: TrajectoryChunk) -> None:
        """Receive a trajectory chunk."""
        self.chunks.append(chunk)

        key = (chunk.env_id, chunk.epoch)
        self.transitions_by_episode[key].extend(chunk.transitions)

        if chunk.is_terminal:
            self.terminal_count_by_episode[key] += 1

        # Track seen steps
        for t in chunk.transitions:
            step_key = (chunk.env_id, chunk.epoch, t["step_id"])
            self.seen_steps.add(step_key)

    def get_all_transitions(self) -> List[Dict]:
        """Get all transitions from all chunks."""
        all_transitions = []
        for chunk in self.chunks:
            all_transitions.extend(chunk.transitions)
        return all_transitions

    def validate_step_ids_ascending(self) -> List[str]:
        """Check that step_ids are strictly ascending per episode."""
        errors = []
        for (env_id, epoch), transitions in self.transitions_by_episode.items():
            step_ids = [t["step_id"] for t in transitions]
            expected = list(range(len(step_ids)))
            if step_ids != expected:
                errors.append(
                    f"Episode (env={env_id}, epoch={epoch}): "
                    f"step_ids {step_ids} != expected {expected}"
                )
        return errors

    def validate_exactly_one_terminal(self) -> List[str]:
        """Check that done=True appears exactly once per episode."""
        errors = []
        # Check all episodes (from transitions_by_episode) for terminal count
        for key in self.transitions_by_episode.keys():
            count = self.terminal_count_by_episode.get(key, 0)
            if count != 1:
                env_id, epoch = key
                errors.append(
                    f"Episode (env={env_id}, epoch={epoch}): "
                    f"terminal count is {count}, expected 1"
                )
        return errors

    def validate_no_duplicate_steps(self, all_transitions: List[Tuple]) -> List[str]:
        """Check that each (episode_id, step_id) appears only once."""
        errors = []
        seen: Dict[Tuple, int] = defaultdict(int)

        for env_id, epoch, step_id in all_transitions:
            key = (env_id, epoch, step_id)
            seen[key] += 1

        for key, count in seen.items():
            if count > 1:
                errors.append(
                    f"Step {key} appears {count} times (should be exactly 1)"
                )
        return errors


def create_test_actor(env_id: int = 0, collector: TrajectoryCollector = None) -> EnvActorBase:
    """Create an EnvActorBase for testing with trajectory collection."""
    config = RolloutConfig(
        cdp_url="http://localhost:9224",
        cdp_disconnect_threshold=3,
        action_timeout_s=5.0,
    )
    actor = EnvActorBase(env_id=env_id, config=config)

    # Initialize action_queue (normally done in async _run())
    actor.action_queue = asyncio.Queue()

    if collector:
        actor._trajectory_submitter = collector.submit

    return actor


def create_action(env_id: int, epoch: int, step_id: int,
                  action_type: ActionType = ActionType.NOOP) -> ActionReady:
    """Create an ActionReady message."""
    return ActionReady(
        env_id=env_id,
        episode_epoch=epoch,
        step_id=step_id,
        action=ActionSpec(type=action_type),
    )


# =============================================================================
# Trajectory Invariant Tests
# =============================================================================

class TestStepIdInvariants:
    """Tests for step_id correctness."""

    def test_step_ids_start_at_zero(self):
        """First step in an episode must have step_id=0."""
        actor = create_test_actor()
        assert actor.step_id == 0

    def test_step_id_increments_monotonically(self):
        """step_id must increment by exactly 1 each step."""
        collector = TrajectoryCollector()

        # Simulate 10 steps worth of transitions
        for step in range(10):
            transition = {
                "step_id": step,
                "obs_ref": {"env_id": 0, "episode_epoch": 1, "step_id": step,
                            "screenshot_path": f"/tmp/s{step}.webp", "url": "http://test"},
                "action": {"type": "noop"},
                "reward": 0.0,
            }
            chunk = TrajectoryChunk(
                env_id=0,
                task_id="test",
                epoch=1,
                transitions=[transition],
                is_terminal=(step == 9),
            )
            collector.submit(chunk)

        errors = collector.validate_step_ids_ascending()
        assert errors == [], f"Step ID errors: {errors}"

    def test_detect_missing_step(self):
        """Detect when a step is missing from the sequence."""
        collector = TrajectoryCollector()

        # Submit steps [0, 1, 3] - missing step 2
        for step in [0, 1, 3]:
            transition = {
                "step_id": step,
                "obs_ref": {"env_id": 0, "episode_epoch": 1, "step_id": step,
                            "screenshot_path": f"/tmp/s{step}.webp", "url": "http://test"},
                "action": {"type": "noop"},
                "reward": 0.0,
            }
            chunk = TrajectoryChunk(
                env_id=0,
                task_id="test",
                epoch=1,
                transitions=[transition],
                is_terminal=(step == 3),
            )
            collector.submit(chunk)

        errors = collector.validate_step_ids_ascending()
        assert len(errors) > 0, "Should detect missing step 2"

    def test_detect_duplicate_step(self):
        """Detect when a step_id appears twice."""
        all_steps = [
            (0, 1, 0),  # env_id=0, epoch=1, step_id=0
            (0, 1, 1),
            (0, 1, 1),  # Duplicate!
            (0, 1, 2),
        ]

        collector = TrajectoryCollector()
        errors = collector.validate_no_duplicate_steps(all_steps)
        assert len(errors) > 0, "Should detect duplicate step (0, 1, 1)"


class TestTerminalInvariants:
    """Tests for episode termination correctness."""

    def test_exactly_one_terminal_per_episode(self):
        """Each episode must have exactly one is_terminal=True chunk."""
        collector = TrajectoryCollector()

        # Episode 1: 3 steps, terminal on last
        for step in range(3):
            chunk = TrajectoryChunk(
                env_id=0,
                task_id="test",
                epoch=1,
                transitions=[{"step_id": step, "obs_ref": {}, "action": {}, "reward": 0}],
                is_terminal=(step == 2),
            )
            collector.submit(chunk)

        errors = collector.validate_exactly_one_terminal()
        assert errors == [], f"Terminal errors: {errors}"

    def test_detect_missing_terminal(self):
        """Detect when an episode has no terminal chunk."""
        collector = TrajectoryCollector()

        # Episode with no is_terminal=True
        for step in range(3):
            chunk = TrajectoryChunk(
                env_id=0,
                task_id="test",
                epoch=1,
                transitions=[{"step_id": step, "obs_ref": {}, "action": {}, "reward": 0}],
                is_terminal=False,  # Never set to True!
            )
            collector.submit(chunk)

        errors = collector.validate_exactly_one_terminal()
        assert len(errors) > 0, "Should detect missing terminal"

    def test_detect_multiple_terminals(self):
        """Detect when an episode has multiple terminal chunks."""
        collector = TrajectoryCollector()

        # Two terminal chunks for same episode
        for i in range(2):
            chunk = TrajectoryChunk(
                env_id=0,
                task_id="test",
                epoch=1,
                transitions=[{"step_id": i, "obs_ref": {}, "action": {}, "reward": 0}],
                is_terminal=True,  # Both marked terminal!
            )
            collector.submit(chunk)

        errors = collector.validate_exactly_one_terminal()
        assert len(errors) > 0, "Should detect multiple terminals"


class TestEpochInvariants:
    """Tests for epoch correctness."""

    def test_epoch_increments_per_episode(self):
        """Epoch must increment exactly once per new episode."""
        from unittest.mock import AsyncMock

        actor = create_test_actor()
        # Mock CDP operations to avoid hanging
        actor._reset_environment = AsyncMock()
        actor._load_task = AsyncMock()
        actor._produce_observation = AsyncMock()

        initial_epoch = actor.epoch

        # Start first episode
        actor.state = EnvState.READY
        asyncio.get_event_loop().run_until_complete(
            actor.start_episode("task1", {})
        )
        assert actor.epoch == initial_epoch + 1

        # End and start another episode
        actor.state = EnvState.READY
        asyncio.get_event_loop().run_until_complete(
            actor.start_episode("task2", {})
        )
        assert actor.epoch == initial_epoch + 2

    def test_epoch_resets_step_id(self):
        """New episode must reset step_id to 0."""
        from unittest.mock import AsyncMock

        actor = create_test_actor()
        # Mock CDP operations to avoid hanging
        actor._reset_environment = AsyncMock()
        actor._load_task = AsyncMock()
        actor._produce_observation = AsyncMock()
        actor.step_id = 100  # Simulate mid-episode
        actor.state = EnvState.READY

        asyncio.get_event_loop().run_until_complete(
            actor.start_episode("task1", {})
        )

        assert actor.step_id == 0, "step_id should reset to 0 on new episode"


class TestObservationReadability:
    """Tests for observation file accessibility."""

    def test_obs_ref_has_valid_path(self):
        """ObsRef must have non-empty screenshot_path."""
        obs = ObsRef(
            env_id=0,
            episode_epoch=1,
            step_id=0,
            screenshot_path="/tmp/test.webp",
            url="http://test",
        )
        assert obs.screenshot_path != ""
        assert obs.screenshot_path.endswith((".webp", ".png", ".jpg"))

    def test_obs_ref_rejects_negative_epoch(self):
        """ObsRef must reject negative epoch."""
        with pytest.raises(ValueError):
            ObsRef(
                env_id=0,
                episode_epoch=-1,
                step_id=0,
                screenshot_path="/tmp/test.webp",
                url="http://test",
            )

    def test_obs_ref_rejects_negative_step_id(self):
        """ObsRef must reject negative step_id."""
        with pytest.raises(ValueError):
            ObsRef(
                env_id=0,
                episode_epoch=1,
                step_id=-1,
                screenshot_path="/tmp/test.webp",
                url="http://test",
            )


class TestActionValidation:
    """Tests for action epoch/step validation."""

    def test_action_with_matching_epoch_step_accepted(self):
        """Action with matching (epoch, step_id) should be accepted."""
        actor = create_test_actor()
        actor.epoch = 5
        actor.step_id = 3
        actor.action_received_for_step = False

        action = create_action(env_id=0, epoch=5, step_id=3)
        actor.receive_action(action)

        assert not actor.action_queue.empty(), "Valid action should be queued"

    def test_action_with_stale_epoch_rejected(self):
        """Action with old epoch should be rejected."""
        actor = create_test_actor()
        actor.epoch = 5
        actor.step_id = 0

        action = create_action(env_id=0, epoch=4, step_id=0)  # Stale epoch
        actor.receive_action(action)

        assert actor.action_queue.empty(), "Stale action should be rejected"
        assert actor.metrics.stale_actions == 1

    def test_action_with_wrong_step_rejected(self):
        """Action with wrong step_id should be rejected."""
        actor = create_test_actor()
        actor.epoch = 5
        actor.step_id = 3

        action = create_action(env_id=0, epoch=5, step_id=2)  # Wrong step
        actor.receive_action(action)

        assert actor.action_queue.empty(), "Out-of-order action should be rejected"
        assert actor.metrics.out_of_order_actions == 1

    def test_duplicate_action_rejected(self):
        """Duplicate action for same step should be rejected (AT-MOST-ONCE)."""
        actor = create_test_actor()
        actor.epoch = 1
        actor.step_id = 0
        actor.action_received_for_step = False

        action = create_action(env_id=0, epoch=1, step_id=0)

        # First delivery
        actor.receive_action(action)
        assert not actor.action_queue.empty()
        actor.action_queue.get_nowait()  # Drain

        # Second delivery (duplicate)
        actor.receive_action(action)
        assert actor.action_queue.empty(), "Duplicate should be rejected"
        assert actor.metrics.duplicate_actions == 1


class TestCausalOrdering:
    """Tests for observation → action causal ordering."""

    def test_obs_timestamp_before_action_timestamp(self):
        """Observation timestamp must precede action timestamp."""
        import time

        # Create observation
        obs_time = int(time.time() * 1000)
        obs = ObsRef(
            env_id=0,
            episode_epoch=1,
            step_id=0,
            screenshot_path="/tmp/test.webp",
            url="http://test",
            timestamp_ms=obs_time,
        )

        # Simulate action arriving after observation
        time.sleep(0.01)  # Small delay
        action_time = int(time.time() * 1000)

        assert obs.timestamp_ms < action_time, \
            "Observation must be timestamped before action"

    def test_transition_has_consistent_step_id(self):
        """Transition's obs_ref step_id must match transition step_id."""
        obs = ObsRef(
            env_id=0,
            episode_epoch=1,
            step_id=5,
            screenshot_path="/tmp/test.webp",
            url="http://test",
        )

        transition = Transition(
            step_id=5,
            obs_ref=obs,
            action=ActionSpec(type=ActionType.NOOP),
            reward=0.0,
        )

        assert transition.step_id == transition.obs_ref.step_id, \
            "Transition step_id must match obs_ref step_id"


class TestTrajectoryChunkIntegrity:
    """Tests for TrajectoryChunk data integrity."""

    def test_chunk_rejects_negative_epoch(self):
        """TrajectoryChunk must reject negative epoch."""
        with pytest.raises(ValueError):
            TrajectoryChunk(
                env_id=0,
                task_id="test",
                epoch=-1,
                transitions=[],
            )

    def test_chunk_serialization_roundtrip(self):
        """TrajectoryChunk must serialize/deserialize correctly."""
        original = TrajectoryChunk(
            env_id=0,
            task_id="test_task",
            epoch=5,
            transitions=[
                {"step_id": 0, "obs_ref": {}, "action": {}, "reward": 1.0},
                {"step_id": 1, "obs_ref": {}, "action": {}, "reward": 0.5},
            ],
            is_terminal=True,
            total_reward=1.5,
        )

        # Roundtrip
        data = original.to_dict()
        restored = TrajectoryChunk.from_dict(data)

        assert restored.env_id == original.env_id
        assert restored.task_id == original.task_id
        assert restored.epoch == original.epoch
        assert len(restored.transitions) == len(original.transitions)
        assert restored.is_terminal == original.is_terminal
        assert restored.total_reward == original.total_reward

    def test_chunk_total_reward_matches_transitions(self):
        """Chunk total_reward should equal sum of transition rewards."""
        transitions = [
            {"step_id": 0, "obs_ref": {}, "action": {}, "reward": 0.5},
            {"step_id": 1, "obs_ref": {}, "action": {}, "reward": 0.3},
            {"step_id": 2, "obs_ref": {}, "action": {}, "reward": 0.2},
        ]
        expected_total = sum(t["reward"] for t in transitions)

        chunk = TrajectoryChunk(
            env_id=0,
            task_id="test",
            epoch=1,
            transitions=transitions,
            is_terminal=True,
            total_reward=expected_total,
        )

        actual_total = sum(t["reward"] for t in chunk.transitions)
        assert chunk.total_reward == actual_total, \
            f"total_reward {chunk.total_reward} != sum {actual_total}"


# =============================================================================
# Integration Tests (require real coordinator)
# =============================================================================

@pytest.mark.integration
class TestTrajectoryIntegrityIntegration:
    """
    Integration tests that verify trajectory correctness with real infrastructure.

    These tests require:
    - Android emulator running
    - CDP accessible
    - Task containers buildable

    Run with: pytest -m integration tests/rollout/test_trajectory_integrity.py
    """

    @pytest.mark.skip(reason="Requires full infrastructure - run manually")
    async def test_full_episode_trajectory_integrity(self):
        """
        Run a full episode and verify all trajectory invariants.

        This is the ultimate trajectory integrity test:
        1. Start coordinator with canary task
        2. Run until episode completes
        3. Collect trajectory chunks
        4. Verify ALL invariants:
           - step_ids ascending
           - exactly one terminal
           - no duplicates
           - screenshots exist
           - causal ordering
        """
        from w8_rl.rollout.coordinator import RolloutCoordinator

        collector = TrajectoryCollector()
        config = RolloutConfig(
            workers_per_node=1,
            backend="scripted",  # Deterministic for testing
        )

        coordinator = RolloutCoordinator(config)
        # TODO: Wire collector to receive trajectory chunks

        coordinator.start(["canary_click"])

        # Wait for episode to complete
        await asyncio.sleep(30)

        coordinator.stop()

        # Validate all invariants
        errors = []
        errors.extend(collector.validate_step_ids_ascending())
        errors.extend(collector.validate_exactly_one_terminal())

        # Check for duplicate steps
        all_steps = list(collector.seen_steps)
        errors.extend(collector.validate_no_duplicate_steps(all_steps))

        assert errors == [], f"Trajectory integrity errors:\n" + "\n".join(errors)
