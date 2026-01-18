"""
Task scheduler abstractions for SPEC-ROLLOUT.

Available schedulers:
- FifoScheduler: Simple FIFO queue (default, matches original behavior)
- ShdsScheduler: Short-Horizon Diversified Scheduler (bucket-based sampling)
"""
from w8_rl.rollout.schedulers.base import TaskScheduler, TaskStats, ema_update
from w8_rl.rollout.schedulers.fifo import FifoScheduler
from w8_rl.rollout.schedulers.shds import ShdsScheduler

__all__ = [
    "TaskScheduler",
    "TaskStats",
    "ema_update",
    "FifoScheduler",
    "ShdsScheduler",
]
