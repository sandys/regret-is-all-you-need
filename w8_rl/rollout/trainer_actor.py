"""
TrainerActor for GRPO trajectory grouping.

Singleton Ray Actor that:
- Collects trajectories from all EnvActors
- Groups trajectories for GRPO (K trajectories per task)
- Computes group-relative advantages
- Writes completed groups to disk

Ray Configuration:
- num_cpus=2: More CPU for advantage computation
- num_gpus=0: No GPU needed (uses Gemini API)
- Singleton: Use named actor with lifetime="detached"
"""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import ray

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.messages import TrajectoryChunk

logger = logging.getLogger(__name__)


@dataclass
class Trajectory:
    """Complete trajectory for a task run."""
    env_id: int
    task_id: str
    epoch: int
    transitions: List[Dict[str, Any]]
    is_terminal: bool
    total_reward: float = 0.0
    start_time: float = 0.0
    end_time: float = 0.0
    advantage: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict."""
        return {
            "env_id": self.env_id,
            "task_id": self.task_id,
            "epoch": self.epoch,
            "transitions": self.transitions,
            "is_terminal": self.is_terminal,
            "total_reward": self.total_reward,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "advantage": self.advantage,
        }

    @classmethod
    def from_chunk(cls, chunk: TrajectoryChunk) -> "Trajectory":
        """Create from TrajectoryChunk."""
        total_reward = sum(t.get("reward", 0.0) for t in chunk.transitions)
        return cls(
            env_id=chunk.env_id,
            task_id=chunk.task_id,
            epoch=chunk.epoch,
            transitions=chunk.transitions,
            is_terminal=chunk.is_terminal,
            total_reward=total_reward,
            start_time=time.time(),
            end_time=time.time(),
        )


@dataclass
class TrainerMetrics:
    """Metrics for TrainerActor."""
    trajectories_received: int = 0
    complete_grpo_groups: int = 0
    abandoned_grpo_groups: int = 0
    flushes_triggered: int = 0
    total_reward: float = 0.0

    # Track rewards for summary
    rewards: List[float] = field(default_factory=list)

    def record_trajectory(self, reward: float) -> None:
        """Record a trajectory's reward."""
        self.trajectories_received += 1
        self.total_reward += reward
        self.rewards.append(reward)

    def get_avg_reward(self) -> float:
        """Get average reward."""
        if not self.rewards:
            return 0.0
        return sum(self.rewards) / len(self.rewards)


class TrainerActorBase:
    """
    Base class for GRPO trajectory grouping.

    This base class contains all the implementation logic and can be
    instantiated directly for testing without Ray.

    Key behaviors:
    - Fire-and-forget receive_trajectory()
    - GRPO grouping (K trajectories per task)
    - Stale group cleanup (timeout)
    - Flush with ray.wait() pattern (non-blocking)

    Called by EnvActor._terminate() via Ray remote.
    """

    def __init__(self, config: RolloutConfig):
        """
        Initialize TrainerActor.

        Args:
            config: RolloutConfig with GRPO parameters
        """
        self.config = config
        self.grpo_k = config.grpo_k
        self.grpo_timeout_s = config.grpo_task_timeout_s
        self.output_dir = Path(config.output_dir) / config.trajectory_subdir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # GRPO grouping
        self.grpo_groups: Dict[str, List[Trajectory]] = {}
        self.group_start_times: Dict[str, float] = {}

        # Hard tasks (abandoned due to timeout)
        self.hard_tasks: set = set()

        # Metrics
        self.metrics = TrainerMetrics()

        # All collected trajectories
        self._all_trajectories: List[Trajectory] = []

        # Pending flush refs (for ray.wait cleanup)
        self._pending_flushes: List[Any] = []

        # Flushed groups (for testing)
        self.flushed_groups: List[tuple] = []
        self.flush_triggered = False

    def receive_trajectory(self, chunk: TrajectoryChunk) -> None:
        """
        Receive trajectory from EnvActor. Fire-and-forget.

        Called by EnvActor._terminate() via Ray remote.

        Args:
            chunk: Trajectory chunk to submit
        """
        self.submit_trajectory(chunk)

    def submit_trajectory(self, chunk: TrajectoryChunk) -> None:
        """
        Fire-and-forget trajectory submission (legacy method name).

        Args:
            chunk: Trajectory chunk to submit
        """
        # Convert to Trajectory
        traj = Trajectory.from_chunk(chunk)

        # Record metrics
        self.metrics.record_trajectory(traj.total_reward)
        self._all_trajectories.append(traj)

        # Initialize group if needed
        if chunk.task_id not in self.grpo_groups:
            self.grpo_groups[chunk.task_id] = []
            self.group_start_times[chunk.task_id] = time.monotonic()

        # Add to group
        self.grpo_groups[chunk.task_id].append(traj)

        logger.debug(
            f"Received trajectory for {chunk.task_id} "
            f"(group size: {len(self.grpo_groups[chunk.task_id])})"
        )

        # Check for complete groups
        self._check_complete_groups()

    def _check_complete_groups(self) -> None:
        """Check and flush complete GRPO groups."""
        for task_id, trajs in list(self.grpo_groups.items()):
            if len(trajs) >= self.grpo_k:
                # Extract complete group
                complete = trajs[:self.grpo_k]
                remaining = trajs[self.grpo_k:]

                # Update or remove group
                if remaining:
                    self.grpo_groups[task_id] = remaining
                else:
                    del self.grpo_groups[task_id]
                    del self.group_start_times[task_id]

                # Trigger flush
                self._trigger_flush(task_id, complete)
                self.metrics.complete_grpo_groups += 1

    def _trigger_flush(self, task_id: str, trajs: List[Trajectory]) -> None:
        """
        Offload flush to background. Non-blocking.

        In production, this would use Ray tasks. For now, synchronous.
        """
        self.flush_triggered = True
        self.flushed_groups.append((task_id, trajs))
        self.metrics.flushes_triggered += 1

        # Compute advantages before flush
        advantages = self.compute_grpo_advantages(trajs)

        # Add advantages to trajectories
        for i, traj in enumerate(trajs):
            trajs[i].advantage = advantages[i]

        # Write to disk
        output_path = self.output_dir / f"{task_id}_{int(time.time())}.json"
        try:
            with open(output_path, "w") as f:
                json.dump([t.to_dict() for t in trajs], f, indent=2)
            logger.info(f"Flushed GRPO group for {task_id} to {output_path}")
        except Exception as e:
            logger.error(f"Failed to flush trajectories: {e}")

        # Cleanup pending flushes (non-blocking check)
        self._cleanup_pending_flushes()

    def _cleanup_pending_flushes(self) -> None:
        """
        Cleanup completed flushes using ray.wait pattern.

        This is the v5 fix: use ray.wait(timeout=0), not ray.get(timeout=0).
        """
        # In production with Ray:
        # ready, pending = ray.wait(self._pending_flushes, timeout=0)
        # self._pending_flushes = list(pending)

        # Without Ray, just clear (synchronous flush already done)
        self._pending_flushes = []

    def check_stale_groups(self) -> None:
        """Check and abandon stale GRPO groups."""
        now = time.monotonic()

        for task_id, start_time in list(self.group_start_times.items()):
            elapsed = now - start_time

            if elapsed > self.grpo_timeout_s:
                # Abandon this group
                logger.warning(
                    f"Abandoning stale GRPO group for {task_id} "
                    f"(waited {elapsed:.1f}s)"
                )

                # Mark as hard task
                self.hard_tasks.add(task_id)
                self.metrics.abandoned_grpo_groups += 1

                # Remove from tracking
                del self.grpo_groups[task_id]
                del self.group_start_times[task_id]

    def compute_grpo_advantages(self, trajs: List[Trajectory]) -> List[float]:
        """
        Compute group advantage for GRPO.

        advantage_i = reward_i - mean(rewards)

        Args:
            trajs: List of trajectories in the group

        Returns:
            List of advantages (same order as input)
        """
        if not trajs:
            return []

        rewards = [t.total_reward for t in trajs]
        mean_reward = sum(rewards) / len(rewards)

        return [r - mean_reward for r in rewards]

    def get_all_trajectories(self) -> List[Trajectory]:
        """Get all collected trajectories."""
        return self._all_trajectories.copy()

    def get_latest_trajectory(self) -> Optional[Trajectory]:
        """Get most recently collected trajectory."""
        if self._all_trajectories:
            return self._all_trajectories[-1]
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Get trainer statistics."""
        return {
            "trajectories_received": self.metrics.trajectories_received,
            "complete_grpo_groups": self.metrics.complete_grpo_groups,
            "abandoned_grpo_groups": self.metrics.abandoned_grpo_groups,
            "flushes_triggered": self.metrics.flushes_triggered,
            "pending_groups": len(self.grpo_groups),
            "hard_tasks": len(self.hard_tasks),
            "total_reward": self.metrics.total_reward,
            "avg_reward": self.metrics.get_avg_reward(),
            "trajectories_collected": len(self._all_trajectories),
        }


@ray.remote(num_cpus=2, num_gpus=0)
class TrainerActor(TrainerActorBase):
    """
    Ray Actor wrapper for TrainerActorBase.

    Ray Configuration:
    - num_cpus=2: Extra CPU for advantage computation
    - num_gpus=0: No GPU needed (uses Gemini API)
    - Singleton: Use named actor with lifetime="detached"

    Use TrainerActorBase directly for testing without Ray.
    """
    pass
