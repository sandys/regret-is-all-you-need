# SPEC-ROLLOUT.md - Rollout Algorithms for Emulator-Centric SWE-RL

This document defines rollout algorithms that exploit your emulator-centric, async Ray infrastructure. It focuses on rollout speed and sample efficiency, independent of reward design.

---

## Why Rollouts Are the Advantage

In browser RL, emulator time dominates. Faster rollouts produce more trajectories per wall time and enable broader task coverage. Your infra already supports:
- Async, no step/episode barriers
- Per-node inference routers
- Emulator reset control
- CDP-level instrumentation

The rollout algorithm should maximize:
- Trajectories per hour
- Candidate task diversity
- Signal density per unit time

Short-horizon rollouts are a good fit because they trade long episode length for more samples, which matches the emulator bottleneck and aligns with recent WebGym observations.

---

## Proposed Rollout Algorithms

### 1) SHDS: Short-Horizon Diversified Scheduler (default)

Goal: maximize trajectories and diversity while still sampling hard tasks.

Key ideas:
- Short horizons for easy tasks to get fast signals
- Longer horizons for hard tasks, but sampled less often
- Maintain a large candidate task set to avoid overfitting

Inputs per task (tracked online):
- success_rate
- mean_steps
- mean_duration_s
- last_seen_time
- difficulty_bucket

Algorithm:
1) Bucket tasks by difficulty
   - easy: success_rate >= 0.6
   - medium: 0.2 <= success_rate < 0.6
   - hard: success_rate < 0.2
2) Sample tasks from a mixed distribution
   - default ratio: 70% easy, 20% medium, 10% hard
3) Assign horizon per bucket
   - easy: max_steps = 8
   - medium: max_steps = 16
   - hard: max_steps = 32
4) Early stop conditions
   - repeated_state_hash
   - no DOM diff improvement for N steps
   - max_steps exceeded

Benefits:
- More trajectories per hour
- Enough hard-task exposure to avoid collapse
- Compatible with GRPO (task groups still respected)

### 2) Bandit-Time Scheduler (advanced)

Goal: maximize reward per wall time.

Score each task by:
```
score = UCB(success_rate, variance) / expected_duration_s
```
Then sample by score, enforcing a minimum diversity constraint (candidate set size).

Use when:
- You need extreme throughput efficiency
- You have reliable per-task duration stats

### 3) FIFO + GRPO (baseline)

Current EnvMaster behavior:
- FIFO queue
- GRPO groups for K trajectories per task

This is the baseline for comparison.

---

## Architecture Changes Required

Current code structure supports basic scheduling but does not expose a strategy interface. To support multiple rollout algorithms at runtime, add these abstractions:

### A) TaskScheduler Interface

```
class TaskScheduler(Protocol):
    def load_tasks(self, task_ids: List[str]) -> None
    def next_task(self, env_id: int) -> Optional[str]
    def on_task_complete(self, task_id: str, outcome: str, steps: int, duration_s: float) -> None
    def on_task_error(self, task_id: str, reason: str) -> None
```

Implementations:
- FifoScheduler (current behavior)
- GrpoScheduler (current pending behavior)
- ShdsScheduler (new)
- BanditScheduler (optional)

### B) HorizonPolicy Interface

```
class HorizonPolicy(Protocol):
    def get_max_steps(self, task_id: str) -> int
```

Implementations:
- FixedHorizonPolicy
- BucketedHorizonPolicy (used by SHDS)

### C) EarlyStopPolicy Interface

```
class EarlyStopPolicy(Protocol):
    def should_stop(self, signals: Dict[str, Any], step_id: int) -> bool
```

Implementations:
- DefaultStopPolicy (repeated state hash, max_steps_exceeded)
- DomProgressStopPolicy (no DOM diff improvement for N steps)

---

## Integration Points (Current Code)

### EnvMaster

Current:
- `_get_next_task()` uses FIFO + GRPO pending.

Required:
- Replace `_get_next_task()` with `self.scheduler.next_task(env_id)`
- Call `self.scheduler.on_task_complete()` from `worker_ready()`
- Call `self.scheduler.on_task_error()` from `worker_error()`

File: `swe_rl/rollout/env_master.py`

### EnvActor

Current:
- No configurable horizon per task
- Uses CDP signals for `max_steps_exceeded`

Required:
- Accept `max_steps` in task payload
- Enforce `max_steps` in loop
- Use `EarlyStopPolicy` in `_should_terminate`

File: `swe_rl/rollout/env_actor.py`

### RolloutConfig + CLI

Current:
- No scheduler selection

Required:
- Add `scheduler_type` enum
- Add `horizon_policy` enum
- Expose in CLI

File: `swe_rl/rollout/config.py`

---

## Runtime Selection (Multiple Algorithms)

Add config fields:
```
rollout_scheduler: "fifo" | "grpo" | "shds" | "bandit"
horizon_policy: "fixed" | "bucketed"
```

EnvMaster constructor selects scheduler:
```
if config.rollout_scheduler == "shds":
    self.scheduler = ShdsScheduler(...)
elif config.rollout_scheduler == "bandit":
    self.scheduler = BanditScheduler(...)
else:
    self.scheduler = FifoScheduler(...)
```

This allows selecting algorithms at execution time without code changes.

---

## Draft Code Skeletons (Docker-only)

These are implementation drafts to be added under `swe_rl/rollout/`. They are not intended to run on the host. All execution must happen inside Docker.

### 1) Scheduler Interfaces and Implementations

File: `swe_rl/rollout/schedulers/base.py`
```python
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol


@dataclass
class TaskStats:
    attempts: int = 0
    successes: int = 0
    mean_steps: float = 0.0
    mean_duration_s: float = 0.0
    last_seen_s: float = 0.0
    difficulty_bucket: str = "unknown"  # easy|medium|hard

    @property
    def success_rate(self) -> float:
        if self.attempts == 0:
            return 0.0
        return self.successes / self.attempts


class TaskScheduler(Protocol):
    def load_tasks(self, task_ids: List[str]) -> None:
        ...

    def next_task(self, env_id: int) -> Optional[str]:
        ...

    def on_task_complete(self, task_id: str, outcome: str, steps: int, duration_s: float) -> None:
        ...

    def on_task_error(self, task_id: str, reason: str) -> None:
        ...

    def get_stats(self) -> Dict[str, float]:
        ...
```

File: `swe_rl/rollout/schedulers/fifo.py`
```python
from collections import deque
from typing import Dict, List, Optional
from .base import TaskScheduler, TaskStats


class FifoScheduler(TaskScheduler):
    def __init__(self) -> None:
        self.queue = deque()
        self.stats: Dict[str, TaskStats] = {}

    def load_tasks(self, task_ids: List[str]) -> None:
        self.queue.extend(task_ids)
        for tid in task_ids:
            self.stats.setdefault(tid, TaskStats())

    def next_task(self, env_id: int) -> Optional[str]:
        if not self.queue:
            return None
        return self.queue.popleft()

    def on_task_complete(self, task_id: str, outcome: str, steps: int, duration_s: float) -> None:
        stat = self.stats.setdefault(task_id, TaskStats())
        stat.attempts += 1
        if outcome == "completed" or outcome == "success":
            stat.successes += 1
        stat.mean_steps = _ema(stat.mean_steps, steps)
        stat.mean_duration_s = _ema(stat.mean_duration_s, duration_s)

    def on_task_error(self, task_id: str, reason: str) -> None:
        stat = self.stats.setdefault(task_id, TaskStats())
        stat.attempts += 1

    def get_stats(self) -> Dict[str, float]:
        return {"queue_size": len(self.queue)}


def _ema(prev: float, new: float, alpha: float = 0.2) -> float:
    if prev == 0.0:
        return new
    return (1 - alpha) * prev + alpha * new
```

File: `swe_rl/rollout/schedulers/shds.py`
```python
import random
import time
from typing import Dict, List, Optional
from .base import TaskScheduler, TaskStats


class ShdsScheduler(TaskScheduler):
    def __init__(self, mix: Dict[str, float], seed: int = 0) -> None:
        self.mix = mix  # {"easy":0.7,"medium":0.2,"hard":0.1}
        self.rand = random.Random(seed)
        self.task_ids: List[str] = []
        self.stats: Dict[str, TaskStats] = {}

    def load_tasks(self, task_ids: List[str]) -> None:
        self.task_ids = list(task_ids)
        for tid in task_ids:
            self.stats.setdefault(tid, TaskStats())

    def next_task(self, env_id: int) -> Optional[str]:
        if not self.task_ids:
            return None
        bucket = self._sample_bucket()
        candidates = [t for t in self.task_ids if self._bucket_of(t) == bucket]
        if not candidates:
            candidates = self.task_ids
        return self.rand.choice(candidates)

    def on_task_complete(self, task_id: str, outcome: str, steps: int, duration_s: float) -> None:
        stat = self.stats.setdefault(task_id, TaskStats())
        stat.attempts += 1
        if outcome == "completed" or outcome == "success":
            stat.successes += 1
        stat.mean_steps = _ema(stat.mean_steps, steps)
        stat.mean_duration_s = _ema(stat.mean_duration_s, duration_s)
        stat.last_seen_s = time.monotonic()
        stat.difficulty_bucket = self._bucket_by_rate(stat.success_rate)

    def on_task_error(self, task_id: str, reason: str) -> None:
        stat = self.stats.setdefault(task_id, TaskStats())
        stat.attempts += 1
        stat.last_seen_s = time.monotonic()
        stat.difficulty_bucket = self._bucket_by_rate(stat.success_rate)

    def get_stats(self) -> Dict[str, float]:
        return {
            "candidate_set_size": len(self.task_ids),
            "easy": sum(1 for s in self.stats.values() if s.difficulty_bucket == "easy"),
            "medium": sum(1 for s in self.stats.values() if s.difficulty_bucket == "medium"),
            "hard": sum(1 for s in self.stats.values() if s.difficulty_bucket == "hard"),
        }

    def _bucket_by_rate(self, rate: float) -> str:
        if rate >= 0.6:
            return "easy"
        if rate >= 0.2:
            return "medium"
        return "hard"

    def _bucket_of(self, task_id: str) -> str:
        return self.stats.get(task_id, TaskStats()).difficulty_bucket

    def _sample_bucket(self) -> str:
        r = self.rand.random()
        if r < self.mix.get("easy", 0.0):
            return "easy"
        if r < self.mix.get("easy", 0.0) + self.mix.get("medium", 0.0):
            return "medium"
        return "hard"


def _ema(prev: float, new: float, alpha: float = 0.2) -> float:
    if prev == 0.0:
        return new
    return (1 - alpha) * prev + alpha * new
```

### 2) Horizon Policies

File: `swe_rl/rollout/horizon.py`
```python
from typing import Dict, Protocol
from .schedulers.base import TaskStats


class HorizonPolicy(Protocol):
    def get_max_steps(self, task_id: str) -> int:
        ...


class FixedHorizonPolicy:
    def __init__(self, max_steps: int) -> None:
        self.max_steps = max_steps

    def get_max_steps(self, task_id: str) -> int:
        return self.max_steps


class BucketedHorizonPolicy:
    def __init__(self, stats: Dict[str, TaskStats], buckets: Dict[str, int]) -> None:
        self.stats = stats
        self.buckets = buckets  # {"easy":8,"medium":16,"hard":32}

    def get_max_steps(self, task_id: str) -> int:
        bucket = self.stats.get(task_id, TaskStats()).difficulty_bucket
        return self.buckets.get(bucket, self.buckets.get("medium", 16))
```

### 3) Early Stop Policies

File: `swe_rl/rollout/early_stop.py`
```python
from typing import Any, Dict, Protocol


class EarlyStopPolicy(Protocol):
    def should_stop(self, signals: Dict[str, Any], step_id: int) -> bool:
        ...


class DefaultStopPolicy:
    def should_stop(self, signals: Dict[str, Any], step_id: int) -> bool:
        return bool(signals.get("task_failed") or signals.get("max_steps_exceeded"))


class DomProgressStopPolicy:
    def __init__(self, patience: int = 3) -> None:
        self.patience = patience
        self._stale_steps = 0

    def should_stop(self, signals: Dict[str, Any], step_id: int) -> bool:
        improved = bool(signals.get("dom_progress"))
        if improved:
            self._stale_steps = 0
            return False
        self._stale_steps += 1
        return self._stale_steps >= self.patience
```

### 4) EnvMaster Wiring (Draft)

File: `swe_rl/rollout/env_master.py`
```python
# In __init__:
from swe_rl.rollout.schedulers.fifo import FifoScheduler
from swe_rl.rollout.schedulers.shds import ShdsScheduler
from swe_rl.rollout.horizon import FixedHorizonPolicy, BucketedHorizonPolicy

if config.rollout_scheduler == "shds":
    self.scheduler = ShdsScheduler(mix=config.shds_bucket_mix, seed=config.seed)
else:
    self.scheduler = FifoScheduler()

if config.horizon_policy == "bucketed":
    self.horizon_policy = BucketedHorizonPolicy(self.scheduler.stats, config.horizon_buckets)
else:
    self.horizon_policy = FixedHorizonPolicy(config.max_steps)
```

```python
# In load_tasks:
self.scheduler.load_tasks(task_ids)
```

```python
# In _dispatch_task:
payload = self.task_payloads.get(task_id, {}).copy()
payload["max_steps"] = self.horizon_policy.get_max_steps(task_id)
```

```python
# In worker_ready:
self.scheduler.on_task_complete(previous_task_id, outcome, steps, duration_s)
```

### 5) EnvActor Wiring (Draft)

File: `swe_rl/rollout/env_actor.py`
```python
# On start_episode:
self.max_steps = int(task_payload.get("max_steps", self.config.max_steps))

# After each action:
if self.step_id >= self.max_steps:
    await self._terminate("max_steps", f"max_steps={self.max_steps}")
    return
```

### 6) Messages (Draft)

File: `swe_rl/rollout/messages.py`
```python
# Extend WorkerReady to include steps and duration
@dataclass
class WorkerReady:
    env_id: int
    previous_task_id: Optional[str] = None
    outcome: Optional[str] = None
    steps: Optional[int] = None
    duration_s: Optional[float] = None
```

### 7) Config and CLI (Draft)

File: `swe_rl/rollout/config.py`
```python
rollout_scheduler: str = "fifo"  # fifo|grpo|shds|bandit
horizon_policy: str = "fixed"    # fixed|bucketed
max_steps: int = 16
shds_bucket_mix: Dict[str, float] = field(default_factory=lambda: {"easy":0.7,"medium":0.2,"hard":0.1})
horizon_buckets: Dict[str, int] = field(default_factory=lambda: {"easy":8,"medium":16,"hard":32})
seed: int = 0
```

CLI flags:
```
--rollout-scheduler shds
--horizon-policy bucketed
--max-steps 16
--shds-bucket-mix easy=0.7,medium=0.2,hard=0.1
--horizon-buckets easy=8,medium=16,hard=32
```

---

## Metrics to Log

Per task:
- success_rate
- mean_steps
- mean_duration_s
- last_seen_time

Per rollout:
- candidate_set_size
- bucket_mix (easy/medium/hard ratio)
- average_horizon
- early_stop_rate
- trajectories_per_hour

These should be emitted by EnvMaster and included in `EnvMaster.get_stats()`.

---

## Uniqueness vs Rollout Thesis

Yes, this rollout design can ride the same thesis about rollouts as a competitive advantage and still be unique. The uniqueness comes from:
- Emulator-centric control and CDP-level early-stop signals
- Short-horizon scheduling tuned to emulator cost
- Mixed-difficulty sampling to preserve diversity
- Pluggable scheduling strategies with online stats

This is distinct from generic WebGym setups because you can instrument Chromium directly and enforce deterministic, low-cost resets.

---

## Implementation Phases

Phase 1: Scheduler Abstraction
- Add TaskScheduler interface
- Implement FifoScheduler (current behavior)
- Wire EnvMaster to TaskScheduler

Phase 2: SHDS
- Implement ShdsScheduler
- Add BucketedHorizonPolicy
- Add task stats tracking

Phase 3: Early Stop Policies
- Implement DomProgressStopPolicy
- Add per-task max_steps in payload

Phase 4: Bandit Scheduler (optional)
- Implement BanditScheduler
- Add diversity constraints

---

## Compatibility Notes

- All changes are local to rollout orchestration. No policy changes required.
- Works with Ray async actors and existing EnvActor/InferenceRouter layout.
- The emulator container remains the central unit of cost; short horizons maximize throughput.
