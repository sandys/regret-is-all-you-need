# ROLLOUT.md - Async Rollout System for SWE-RL (v8)

---

## Implementation Status (v8.2 - 2026-01-11)

### Integration Complete

Components in `swe_rl/rollout/` are now **integrated with real infrastructure**:

| Component | File | Status |
|-----------|------|--------|
| Messages | `messages.py` | ✅ Complete |
| Config | `config.py` | ✅ Complete (with cdp_url) |
| EnvActor | `env_actor.py` | ✅ **Integrated with CDPClient** |
| EnvMaster | `env_master.py` | ✅ Complete |
| InferenceRouter | `inference_router.py` | ✅ Complete |
| TrainerActor | `trainer_actor.py` | ✅ Complete |
| Coordinator | `coordinator.py` | ✅ **Integrated with TaskBuilders** |
| PolicyBackend | `policy_backend.py` | ✅ Complete (Gemini via Vertex AI) |
| Canary Tasks | `tasks/canary_*` | ✅ **Created (click, type, scroll)** |

### Integration Details (v8.2)

**Phase A: EnvActor ↔ CDPClient** ✅
- `_connect_cdp()` → Uses real CDPClient from `swe_rl/browser/cdp_client.py`
- `_capture_obs()` → Real screenshot via CDP, WebP compression
- `_apply_action()` → Real action execution via CDP + ChromiumRL signals
- `_reset_environment()` → CDP reconnect (emulator restart external)
- `_load_task()` → Navigate to task serve URL

**Phase B: Coordinator ↔ TaskBuilders** ✅
- `_load_task_payloads()` → Reads metadata.json from task directories
- Auto-loads payloads in `start()` if not provided
- Supports SWE-bench, Design2Code, and canary tasks

**Phase C: Canary Tasks** ✅
- `tasks/canary_click/` → Button click verification
- `tasks/canary_type/` → Text input verification
- `tasks/canary_scroll/` → Scroll to target verification

**Phase D: Validation** ✅ Complete (2026-01-11)
- Canary tasks validated successfully

### Validation Scorecard (Phase D)

```bash
# Run canary validation:
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    python scripts/validate_canary.py

# Scorecard (last run: 2026-01-11):
| Metric              | Target  | Actual | Pass? |
|---------------------|---------|--------|-------|
| Canary tasks        | 3/3     | 3/3    | [x]   |
| CDP connection      | Yes     | Yes    | [x]   |
| Click action        | Pass    | Pass   | [x]   |
| Type action         | Pass    | Pass   | [x]   |
| Scroll action       | Pass    | Pass   | [x]   |
```

**NOTE:** If you get Docker permission errors, check your Docker socket GID:
`stat -c '%g' /var/run/docker.sock` and set `DOCKER_GID=<value>` when running.

### Integration Order

```
Phase A: EnvActor + CDPClient
    ↓
Phase B: Coordinator + TaskBuilders
    ↓
Phase C: Canary Tasks
    ↓
Phase D: Validation Scorecard
    ↓
Replace ./scripts/run_all_tasks.sh with rollout system
```

### Files to Modify

| File | Change |
|------|--------|
| `swe_rl/rollout/env_actor.py` | Add real CDP connection, screenshot capture, action execution |
| `swe_rl/rollout/coordinator.py` | Wire to SWEBenchBuilder, Design2CodeBuilder |
| `swe_rl/rollout/policy_backend.py` | Real Gemini API calls (use existing `swe_rl/openhands/agent.py` patterns) |
| `tasks/canary/` | Create 3 simple HTML task directories |
| `tests/rollout/validation/` | Add throughput, canary, trajectory tests |

---

## Overview

This document describes the **fully async** rollout system for SWE-RL/SkyRL. The rollout system enables parallel trajectory collection across multiple Android emulators with WootzApp browsers.

**Key Insights from Related Work:**
- WebServ (Lu et al. 2025): 200+ concurrent browser+server containers using lightweight LXC
- BrowserGym (ServiceNow): Gym API for Chromium via Playwright
- WebArena (CMU/Meta): Dockerized websites with browser_env module
- IMPALA/SEED-RL: Decoupled actor-learner with inference queue

**Our Innovations:**
1. **Userspace reboot** as RL reset primitive (10-15s vs 60-180s) - Android analogue of WebServ's LXC snapshotting
2. **Browser-owned CDP** - we control the browser itself (WootzApp)
3. **Fully async inference** - no `ray.get()` in hot loops
4. **Reference-based observation transport** - screenshots stay local, only refs traverse Ray
5. **Switchable backends** - Gemini (remote API) or local VLM (concurrent inference)
6. **Per-node inference routing** - Screenshots stay node-local, inference actors colocated

---

## Critical Design Fixes (v7 → v8)

v8 adds **WebGym-style semantics**: explicit state machines, no step/episode/batch barriers, and operation-specific queues.

### Problem 21: No State Machines (v7 AMBIGUITY)

v7 described components but left state transitions implicit. Engineers couldn't implement without interpretation.

**Solution (v8):** Full state machines for EnvWorker (8 states), InferenceRouter (5 states), EnvMaster (3 states).

### Problem 22: Step Barrier Unclear (v7 AMBIGUITY)

v7 didn't specify: does an env wait for other envs before stepping?

**Solution (v8):** Explicit "no step barrier" - each env waits only for its own action via local `action_queue`.

### Problem 23: Episode Barrier Unclear (v7 AMBIGUITY)

v7 didn't specify: does the system wait for all envs to finish episodes before starting new ones?

**Solution (v8):** Explicit "no episode barrier" - EnvMaster dispatches immediately on `WorkerReady`.

### Problem 24: Global Queue Starvation (v7 INEFFICIENCY)

v7 used a single obs queue. Navigation requests block screenshots, causing GPU starvation cycles.

**Solution (v8):** Operation-specific queues (Navigate/Screenshot/Execute/Eval) inside EnvWorker.

### Problem 25: Batch Barrier Unclear (v7 AMBIGUITY)

v7 didn't specify: does InferenceRouter wait for "all envs reach step t" before batching?

**Solution (v8):** Explicit "no batch barrier" - `max_wait_ms OR max_batch_size`, never wait on stragglers.

### Problem 26: CDP Disconnect Handling (v7 MISSING)

v7 didn't specify: what happens when CDP disconnects mid-episode?

**Solution (v8):** CDP disconnect is a state transition (DEGRADED → RESETTING), not an exception.

### Problem 27: Actor Crash Policy (v7 MISSING)

v7 didn't specify: what happens when EnvWorker crashes?

**Solution (v8):** Explicit restart policies, flapping node detection, quarantine mechanism.

---

## Critical Design Fixes (v6 → v7)

### Problem 17: Backend Timeout Missing (v6 RISK)

v6 `_await_ref()` uses `timeout=None`, which hangs indefinitely if backend stalls:
```python
# RISKY: No timeout - one bad request poisons throughput
ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=None)
```

**Problem:** If Gemini has a network stall or vLLM server hangs, the InferenceRouter blocks forever, starving all envs on that node.

**Solution (v7):** Add timeout + NOOP fallback + abort logic:
```python
async def _await_ref(self, obj_ref: ray.ObjectRef, timeout_s: float = 60.0) -> Optional[Any]:
    """
    Await Ray ObjectRef with timeout. Returns None on timeout.
    v7 FIX: Prevents indefinite hangs from backend stalls.
    """
    ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=timeout_s)
    if not ready:
        self.metrics.record_backend_timeout()
        return None  # Caller returns NOOP action or aborts batch
    return ray.get(ready[0])
```

Caller handling:
```python
actions = await self._await_ref(self.backend.infer.remote(batch_full), timeout_s=60.0)
if actions is None:
    # Backend timed out - return NOOP for all pending obs
    actions = ["NOOP"] * len(batch_full)
    self.metrics.record_batch_timeout(len(batch_full))
```

### Problem 18: LocalVLM Placement Not Enforced (v6 INCOMPLETE)

v6 describes per-node LocalVLM placement but doesn't enforce it as a hard requirement.

**Problem:** Without enforcement, misconfiguration leads to cross-node image payloads, defeating the locality benefit.

**Solution (v7):** Add explicit placement invariant with runtime assertion:
```python
# v7: HARD PLACEMENT INVARIANT
# In LocalVLM mode, each InferenceRouter MUST call a backend on the SAME node.
# This is enforced at Coordinator init:

if config.backend == "local_vlm":
    # One backend per GPU node - routers are already per-node
    assert len(self.inference_routers) == len(self.gpu_backends), \
        "LocalVLM mode requires 1:1 router-to-backend mapping per node"
```

### Problem 19: FairScheduler Scans Empty Queues (v6 INEFFICIENCY)

v6 FairScheduler iterates all env queues in round-robin, even when most are empty:
```python
# WASTEFUL at scale: scans 40 queues when only 5 have data
for _ in range(len(self.env_ids)):
    env_id = next(self.round_robin)
    try:
        obs = self.env_queues[env_id].get_nowait()  # Usually empty
```

**Problem:** At 40+ envs, this becomes O(N) scanning per batch collection.

**Solution (v7):** Track non-empty env set, only iterate those:
```python
class FairScheduler:
    def __init__(self, env_ids: List[int], max_queue_per_env: int = 2):
        self.env_queues = {env_id: asyncio.Queue(maxsize=max_queue_per_env) for env_id in env_ids}
        self.non_empty_envs: Set[int] = set()  # v7: Track non-empty queues
        self.env_ids = env_ids

    def submit(self, obs_ref: ObsRef) -> bool:
        queue = self.env_queues.get(obs_ref.env_id)
        if queue is None or queue.full():
            return False
        queue.put_nowait(obs_ref)
        self.non_empty_envs.add(obs_ref.env_id)  # v7: Mark as non-empty
        return True

    async def get_batch(self, max_size: int, max_wait_ms: float) -> List[ObsRef]:
        batch = []
        deadline = time.monotonic() + (max_wait_ms / 1000)

        while len(batch) < max_size and time.monotonic() < deadline:
            # v7: Only iterate non-empty queues
            for env_id in list(self.non_empty_envs):
                queue = self.env_queues[env_id]
                if queue.empty():
                    self.non_empty_envs.discard(env_id)
                    continue
                batch.append(queue.get_nowait())
                if len(batch) >= max_size:
                    break

            if not batch:
                await asyncio.sleep(0.005)

        return batch
```

### Problem 20: GRPO Scheduler Not Fully Wired (v6 INCOMPLETE)

v6 shows `get_complete_groups()` as a stub (`pass`), and GRPO scheduler isn't integrated with Coordinator task assignment.

**Problem:** Without full wiring, GRPO grouping logic exists but isn't used in the actual training loop.

**Solution (v7):** Complete implementation + wire to Coordinator:
```python
class GRPOTaskScheduler:
    def get_complete_groups(self) -> List[Tuple[str, List[Trajectory]]]:
        """
        Return completed GRPO groups (task_id, trajectories).
        v7 FIX: Actually implemented, not a stub.
        """
        complete = []
        for task_id, trajs in list(self.grpo_groups.items()):
            if len(trajs) >= self.config.k_rollouts:
                # Take exactly K, leave remainder for next group
                complete.append((task_id, trajs[:self.config.k_rollouts]))
                remaining = trajs[self.config.k_rollouts:]
                if remaining:
                    self.grpo_groups[task_id] = remaining
                else:
                    del self.grpo_groups[task_id]
        return complete
```

TrainerActor integration:
```python
class TrainerActor:
    def get_ready_grpo_groups(self) -> List[Tuple[str, List[Trajectory]]]:
        """Called by training loop to get GRPO-ready trajectory groups."""
        return self.grpo_scheduler.get_complete_groups()
```

---

## Critical Design Fixes (v4 → v5)

### Problem 5: `ray.get()` in Async Hot Path (v4 BUG)

v4 InferenceActor had:
```python
# BAD: ray.get() is blocking, defeats async
actions = await ray.get(self.backend.infer.remote(batch))
```

**Solution (v5):** Await ObjectRef directly via `asyncio.wrap_future()`:
```python
# GOOD: True async - awaits without blocking
obj_ref = self.backend.infer.remote(batch)
actions = await asyncio.wrap_future(obj_ref.future())
```

### Problem 6: Inconsistent EnvActor Validation (v4 BUG)

v4 showed validation in one code block but not in the Components section. The inconsistency would cause bugs.

**Solution (v5):** Single canonical `receive_action()` with validation - ALL code blocks use it.

### Problem 7: ObsRef Assumes Same-Node Without Enforcement (v4 BUG)

v4 `_load_screenshot()` reads local paths, but Ray doesn't guarantee placement:
```python
# BREAKS if inference runs on different node
Path(obs.screenshot_path).read_bytes()
```

**Solution (v5):** Per-node InferenceRouter. EnvActors submit to their local router, which batches and calls backend.

```
Node 0                           Node 1
┌──────────────┐                ┌──────────────┐
│ EnvActor 0   │                │ EnvActor 2   │
│ EnvActor 1   │                │ EnvActor 3   │
│ InfRouter(0) │                │ InfRouter(1) │
└──────┬───────┘                └──────┬───────┘
       │ screenshots                   │ screenshots
       │ local to node                 │ local to node
       └───────────┬───────────────────┘
                   ▼
           PolicyBackend (shared)
```

### Problem 8: TrainerActor Flush Cleanup Bug (v4 BUG)

v4 used `ray.get(ref, timeout=0)` to poll - but this **throws** `GetTimeoutError`, not returns False:
```python
# BAD: throws exception if not ready
if not ray.get(ref, timeout=0):
```

**Solution (v5):** Use `ray.wait()` to poll without exception:
```python
# GOOD: non-blocking poll
ready, pending = ray.wait(self._pending_flushes, timeout=0)
self._pending_flushes = pending
```

### Problem 9: LocalVLMBackend "Batching" is Misleading (v4 DOC)

v4 claimed "true GPU batching" but implementation is N concurrent HTTP requests:
```python
# NOT batched - N separate requests
await asyncio.gather(*[client.create(...) for msgs in messages_batch])
```

**Solution (v5):** Rename to "concurrent local inference." Document that vLLM server may batch internally, but we don't control it.

### Problem 10: Backpressure/Fairness Not Wired (v4 INCOMPLETE)

v4 defined `FairScheduler` but InferenceActor uses a plain `asyncio.Queue()` with no maxsize.

**Solution (v5):** Wire FairScheduler into InferenceRouter. Enforce per-env queues with maxsize.

---

## Critical Design Fixes (v5 → v6)

### Problem 11: `asyncio.wrap_future(obj_ref.future())` Not Version-Safe (v5 BUG)

v5 proposed:
```python
# RISKY: ObjectRef.future() behavior varies by Ray version
obj_ref = self.backend.infer.remote(batch)
actions = await asyncio.wrap_future(obj_ref.future())
```

**Problem:** `ObjectRef.future()` is not guaranteed to return a compatible asyncio Future in all Ray versions. This can cause deadlocks under load.

**Solution (v6):** Use Ray's thread-safe async pattern:
```python
# GOOD: Version-safe async wait via thread pool
async def _await_ref(self, obj_ref: ray.ObjectRef):
    """Await Ray ObjectRef without blocking event loop."""
    ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=None)
    return ray.get(ready[0])

# Usage in batch loop:
actions = await self._await_ref(self.backend.infer.remote(batch_full))
```

This moves the blocking `ray.wait()` to a thread pool worker, keeping the asyncio event loop responsive.

### Problem 12: Backpressure Contract Inconsistent (v5 BUG)

v5 defined `InferenceRouter.submit_obs()` returning `bool`, but EnvActor uses:
```python
# EnvActor can't handle the bool - it's fire-and-forget
inference_router.submit_obs.remote(obs_ref)  # Return value ignored
```

**Problem:** The bool return is unusable because `.remote()` is async. Backpressure signaling is half-implemented.

**Solution (v6):** Remove the bool return. Backpressure is enforced solely via:
1. Per-env in-flight token limit in EnvActor (`max_in_flight = 2`)
2. FairScheduler queue drops (recorded in metrics)
3. Rate limiting at backend layer

```python
# v6: Fire-and-forget, metrics-only backpressure
def submit_obs(self, obs: ObsRef) -> None:
    """Fire-and-forget submission. Drops are recorded in metrics."""
    if not self.fair_scheduler.submit(obs):
        self.metrics.record_dropped(obs.env_id)
        return
```

### Problem 13: Coordinator env_to_router Mapping Bug (v5 BUG)

v5 used enumerate index instead of worker_id:
```python
# BAD: i is list index, not worker_id
for i, actor in enumerate(self.env_actors):
    env_to_router[i] = self.inference_routers[node_idx]
```

**Problem:** If env_ids are non-contiguous or creation order changes, mapping breaks.

**Solution (v6):** Track worker_id explicitly during creation:
```python
# v6: Map by explicit worker_id
self.env_actor_map: Dict[int, ray.actor.ActorHandle] = {}  # worker_id -> actor
for env_id in env_ids:
    actor = EnvActor.options(...).remote(worker_id=env_id, ...)
    self.env_actor_map[env_id] = actor
    self.env_to_router[env_id] = router
```

### Problem 14: EnvActor step_id Variable Typo (v5 BUG)

v5 EnvActor had:
```python
# BAD: self.step_id is undefined!
obs = next_obs
self.step_id += 1  # Should be self.expected_step_id
```

**Solution (v6):** Fix to use correct variable:
```python
obs = next_obs
# (expected_step_id already incremented after action received)
```

### Problem 15: LocalVLMBackend Placement Not Explicit (v5 INCOMPLETE)

v5 diagram shows "shared" PolicyBackend, but for LocalVLM this causes cross-node image payload traffic.

**Solution (v6):** Explicit placement guidance:
- **Gemini mode:** Single shared backend (remote API, no GPU)
- **LocalVLM mode:** One backend per GPU node, routers route locally

```
v6 LocalVLM Placement:

Node 0 (GPU)                      Node 1 (GPU)
┌────────────────────────┐       ┌────────────────────────┐
│ EnvActor 0, 1          │       │ EnvActor 2, 3          │
│ InferenceRouter 0      │       │ InferenceRouter 1      │
│ LocalVLMBackend 0 (GPU)│       │ LocalVLMBackend 1 (GPU)│
└────────────────────────┘       └────────────────────────┘
         ↓ local                          ↓ local
   No cross-node traffic           No cross-node traffic
```

### Problem 16: batch_utilization Metric Misleading (v5 NAMING)

v5 called it `batch_utilization` but it's actually concurrency utilization (neither backend does true GPU batching).

**Solution (v6):** Rename to `concurrency_utilization` throughout.

---

## Critical Design Fixes (v3 → v4)

### Problem 1: Hidden Synchronization (v1 → v2)
```python
# BAD: v1 blocked on every step
action = ray.get(self.learner.get_action.remote(obs))  # BLOCKS
next_obs = ray.get(actor.step.remote(action))           # BLOCKS
```

**Solution (v2):** Decoupled inference queue - envs emit observations when ready, inference batches opportunistically.

### Problem 2: Missing step_id Ordering (v2 → v4)

EnvActor didn't validate step_id ordering, leading to silent corruption from:
- Late/stale actions from previous steps
- Out-of-order dispatch due to CDP/network flakiness
- Actions arriving after env reset

**Solution (v4):** Strict epoch+step_id validation:
```python
# EnvActor validates actions before consuming
if action.epoch != self.current_epoch:
    return  # Stale action from previous episode - drop
if action.step_id != self.expected_step_id:
    return  # Out-of-order - drop (or buffer if step_id > expected)
```

### Problem 3: Hardwired Gemini Backend (v3 → v4)

InferenceActor was hardwired to Gemini API calls, preventing local VLM inference.

**Solution (v4):** PolicyBackend abstraction with two implementations:
- `GeminiBackend` - Remote API, concurrency-limited, no GPU
- `LocalVLMBackend` - GPU batch inference via vLLM server

### Problem 4: Unsafe TrainerActor Flush (v3 → v4)

`asyncio.create_task()` in sync Ray actor methods doesn't work reliably - no event loop running.

**Solution (v4):** Explicit async actor pattern with Ray's `@ray.remote` async support.

---

## Architecture (v8)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         ROLLOUT SYSTEM (v8)                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  NODE 0 (colocated)                   NODE 1 (colocated)                    │
│  ┌────────────────────────────┐      ┌────────────────────────────┐         │
│  │ ┌──────────┐ ┌──────────┐  │      │ ┌──────────┐ ┌──────────┐  │         │
│  │ │EnvActor 0│ │EnvActor 1│  │      │ │EnvActor 2│ │EnvActor 3│  │         │
│  │ │ emulator │ │ emulator │  │      │ │ emulator │ │ emulator │  │         │
│  │ │ epoch+   │ │ epoch+   │  │      │ │ epoch+   │ │ epoch+   │  │         │
│  │ │ step_id  │ │ step_id  │  │      │ │ step_id  │ │ step_id  │  │         │
│  │ └────┬─────┘ └────┬─────┘  │      │ └────┬─────┘ └────┬─────┘  │         │
│  │      │ ObsRef     │        │      │      │ ObsRef     │        │         │
│  │      └─────┬──────┘        │      │      └─────┬──────┘        │         │
│  │            ▼               │      │            ▼               │         │
│  │ ┌────────────────────────┐ │      │ ┌────────────────────────┐ │         │
│  │ │   INFERENCE ROUTER 0   │ │      │ │   INFERENCE ROUTER 1   │ │         │
│  │ │  - FairScheduler       │ │      │ │  - FairScheduler       │ │         │
│  │ │  - Per-env queues (2)  │ │      │ │  - Per-env queues (2)  │ │         │
│  │ │  - Screenshot loading  │ │      │ │  - Screenshot loading  │ │         │
│  │ │  - Micro-batching      │ │      │ │  - Micro-batching      │ │         │
│  │ └───────────┬────────────┘ │      │ └───────────┬────────────┘ │         │
│  │             │              │      │             │              │         │
│  │  screenshots│local         │      │  screenshots│local         │         │
│  │  /tmp/obs/0/│              │      │  /tmp/obs/2/│              │         │
│  │  /tmp/obs/1/│              │      │  /tmp/obs/3/│              │         │
│  └─────────────┼──────────────┘      └─────────────┼──────────────┘         │
│                │ ObsFull (with bytes)              │                        │
│                └──────────────┬────────────────────┘                        │
│                               ▼                                             │
│                ┌─────────────────────────────────┐                          │
│                │        POLICY BACKEND           │   v6: Mode-dependent     │
│                ├─────────────────────────────────┤                          │
│                │ GeminiBackend (shared)          │   Remote API, any node   │
│                │ LocalVLMBackend (per GPU node)  │   v6: Colocated routing  │
│                └─────────────────┬───────────────┘                          │
│                                  │                                          │
│                ┌─────────────────┴───────────────┐                          │
│                │ Actions (with epoch + step_id)  │                          │
│                └────────────────┬────────────────┘                          │
│                                 │                                           │
│        ┌────────────────────────┼────────────────────────┐                  │
│        ▼                        ▼                        ▼                  │
│  ┌──────────┐            ┌──────────┐            ┌──────────┐               │
│  │EnvActor 0│            │EnvActor 1│            │EnvActor N│               │
│  │ validate │            │ validate │            │ validate │               │
│  │ epoch+   │            │ epoch+   │            │ epoch+   │               │
│  │ step_id  │            │ step_id  │            │ step_id  │               │
│  └────┬─────┘            └────┬─────┘            └────┬─────┘               │
│       │                       │                       │                     │
│       │  Trajectory           │  Trajectory           │  (fire-and-forget) │
│       └───────────────────────┼───────────────────────┘                     │
│                               ▼                                             │
│                ┌─────────────────────────────────┐                          │
│                │         TRAINER ACTOR           │   COLD PATH              │
│                │  - Traj Buffer                  │                          │
│                │  - GRPO Grouping                │                          │
│                │  - ray.wait() flush cleanup     │   v5: Fixed              │
│                │  - Metrics                      │                          │
│                └─────────────────────────────────┘                          │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### v8 Key Changes from v7 (WebGym-Style)

| Aspect | v7 | v8 |
|--------|-----|-----|
| State machines | None (implicit transitions) | Full state machines with transition tables |
| Step barrier | Unclear | Explicit: each env waits only on own action |
| Episode barrier | Unclear | Explicit: immediate slot reassignment |
| Batch barrier | May wait for "full batch" | `max_wait_ms OR max_batch_size`, no stragglers |
| Global queue | Single obs queue | Operation-specific queues (N/S/E/R) |
| CDP disconnect | Exception? | State transition to DEGRADED |
| Actor crashes | Undefined | Restart policies + node quarantine |
| Burstiness | Not tracked | `cpu_utilization_variance` metric |

### v7 Key Changes from v6

| Aspect | v6 | v7 |
|--------|-----|-----|
| Backend await | `timeout=None` (hangs forever) | Timeout + NOOP fallback |
| LocalVLM placement | Described (not enforced) | Hard invariant + runtime assertion |
| FairScheduler | Scans all queues O(N) | Non-empty set O(active) |
| GRPO scheduler | `get_complete_groups()` stub | Fully implemented + wired |
| Timeout metrics | None | `backend_timeout`, `batch_timeout` |

### v6 Key Changes from v5

| Aspect | v5 | v6 |
|--------|-----|-----|
| Async await | `asyncio.wrap_future(ref.future())` (fragile) | `asyncio.to_thread(ray.wait, ...)` (robust) |
| Backpressure signal | `submit_obs()` returns bool (unused) | Fire-and-forget, metrics-only |
| Env/router mapping | Enumerate index (bug-prone) | Explicit worker_id mapping |
| step_id increment | `self.step_id` (undefined!) | Removed (already incremented) |
| LocalVLM placement | "shared" (cross-node traffic) | Per GPU node (colocated) |
| Metric naming | `batch_utilization` (misleading) | `concurrency_utilization` |

### v5 Key Changes from v4

| Aspect | v4 | v5 |
|--------|-----|-----|
| Screenshot loading | Assumed same-node | Per-node InferenceRouter guarantees locality |
| Inference call | `ray.get()` in async (BUG) | `asyncio.to_thread(ray.wait, ...)` (v6 fix) |
| EnvActor.receive_action | Inconsistent validation | Validated in ALL code paths |
| Flush cleanup | `ray.get(timeout=0)` throws | `ray.wait(timeout=0)` returns |
| LocalVLM | "true batching" (misleading) | "concurrent requests" (accurate) |
| Fairness | FairScheduler defined but unused | Wired into InferenceRouter |

### Key Difference from v1

| Aspect | v1 (Broken) | v2 (Fixed) |
|--------|-------------|------------|
| Inference | `ray.get()` per step | Queue + micro-batch |
| Env blocking | Waits on inference | Never blocks |
| Cross-env batching | None | 8-16 obs per batch |
| Trajectory submit | Blocking | Fire-and-forget |
| Actor count | 2 (Env + Learner) | 3 (Env + Inference + Trainer) |

---

## Rollout Semantics Contract (v8 NEW - WebGym-Style)

This section defines the precise control-plane semantics. Engineers can implement without interpretation drift.

**WebGym's Key Insight:** "burst-idle" utilization happens because step/episode barriers force all envs to wait for the slowest. The fix: no step/episode barriers; everything is request/response per env with decoupled queues.

---

### 1. State Machine: EnvWorker (Ray EnvActor)

**Purpose:** Own emulator+browser+CDP; execute env operations; produce obs refs; apply actions strictly by `(epoch, step_id)`.

#### States

| State | Description |
|-------|-------------|
| BOOTING | Process started; emulator/browser not ready |
| READY | Has CDP, idle, can accept `StartEpisode(task)` |
| RESETTING | Performing userspace reboot / browser reset, establishing new epoch |
| OBSERVING | Executing post-action stabilization and producing `ObsReady` |
| WAITING_ACTION | Waiting for `ActionReady(epoch, step_id)` |
| ACTING | Applying action via CDP |
| TERMINATING | Writing final transition, cleaning up, returning to READY |
| DEGRADED | CDP unstable / repeated timeouts; triggers RESETTING with escalation |

#### Events (Inputs)

- `StartEpisode(task_id, task_payload)` - from EnvMaster
- `ActionReady(env_id, epoch, step_id, action)` - from InferenceRouter
- `ResetNow(reason)` - from watchdog
- `StopWorker` - shutdown

#### Outputs (Messages)

- `ObsReady(env_id, epoch, step_id, obs_ref, metadata)` - to Router
- `TrajectoryChunk(env_id, task_id, transitions...)` - to Trainer
- `EnvError(env_id, reason, counters...)` - to EnvMaster

#### Transition Table

```
BOOTING → READY
  Condition: emulator started + browser launched + CDP connected

READY → RESETTING
  Trigger: StartEpisode(task)
  Action: increment epoch, clear buffers, perform fast reset, reconnect CDP

RESETTING → OBSERVING
  Condition: CDP connected + initial page/task loaded

OBSERVING → WAITING_ACTION
  Action: emit ObsReady(env_id, epoch, step_id, obs_ref), start action timeout

WAITING_ACTION → ACTING
  Trigger: ActionReady with EXACT MATCH (epoch, step_id)
  Guard: DROP if epoch mismatched, DROP if step_id != expected

WAITING_ACTION → TERMINATING
  Trigger: action timeout OR router sends ABORT_EPISODE

ACTING → OBSERVING
  Action: execute action via CDP, increment step_id if success

TERMINATING → READY
  Action: flush last chunk (fire-and-forget), release in-flight tokens

Any → DEGRADED
  Trigger: repeated CDP disconnects, repeated env op timeouts
```

#### State Diagram

```
BOOTING
  ↓ (CDP ready)
READY
  ↓ StartEpisode(task)
RESETTING ──(CDP ok)──► OBSERVING ──emit ObsReady──► WAITING_ACTION
   ▲                                                    │         │
   │                                             ActionReady    timeout
   │                                                    ▼         ▼
   └──────(degraded)────── DEGRADED ◄── ACTING ─────── TERMINATING
                                         │                    │
                                         └── done? ───────────┘
                                                 ↓
                                               READY
```

---

### 2. State Machine: InferenceRouter (Per-Node Ray Actor)

**Purpose:** Accept `ObsReady`, batch opportunistically, call `PolicyBackend`, dispatch `ActionReady`. **No global step barriers.**

#### States

| State | Description |
|-------|-------------|
| IDLE | No pending observations |
| COLLECTING | Collecting obs up to `max_batch_size` OR `max_wait_ms` |
| INFERRING | Calling backend (Gemini/local) |
| DISPATCHING | Sending actions to EnvWorkers |
| DEGRADED | Backend timeouts, rate limit pressure |

#### Transition Contract

```
IDLE → COLLECTING
  Trigger: first obs arrives

COLLECTING → INFERRING
  Trigger: batch_size == max_batch_size OR max_wait_ms elapsed
  (WebGym-like: NO waiting on stragglers)

INFERRING → DISPATCHING
  Trigger: backend returns OR timeout (send ABORT_EPISODE)

DISPATCHING → IDLE/COLLECTING
  If queue empty → IDLE, else → COLLECTING
```

#### State Diagram

```
IDLE ──obs──► COLLECTING ──(size or wait)──► INFERRING ─► DISPATCHING ─► (IDLE/COLLECTING)
                   ▲                           │ timeout
                   └─────────(more obs)────────└──► send ABORT
```

---

### 3. State Machine: EnvMaster (Routing + Admission Control)

**Purpose:** Allocate tasks to EnvWorkers; ensure no node overload.

| State | Description |
|-------|-------------|
| RUNNING | Dispatching tasks |
| DRAINING | Stop assigning new, allow finish |
| DEGRADED_NODE(node_id) | Reduce load on unstable node |

**Policy:** Immediate slot reassignment on `WorkerReady` (**no episode barrier**).

---

### 4. Message Types (v8 Canonical)

```python
@dataclass
class ObsReady:
    env_id: int
    episode_epoch: int
    step_id: int
    obs_ref: ObsRef
    deadline_ms: Optional[int] = None
    task_id: Optional[str] = None

@dataclass
class ActionReady:
    env_id: int
    episode_epoch: int
    step_id: int
    action: ActionSpec
    policy_metadata: Optional[dict] = None

@dataclass
class TrajectoryChunk:
    env_id: int
    task_id: str
    epoch: int
    transitions: List[dict]
    is_terminal: bool = False

@dataclass
class EnvError:
    env_id: int
    node_id: str
    reason: str
    counters: dict
```

---

### 5. What Blocks on What (WebGym-Like)

| Component | Blocks On | Does NOT Block On |
|-----------|-----------|-------------------|
| EnvWorker | Its own action for current step | Other envs, global batches |
| InferenceRouter | max_wait_ms OR max_batch_size | "Full batch" from all envs |
| EnvMaster | Nothing (fire-and-forget) | Episode completion from all envs |

**Key guarantees:**
- **No step barrier:** EnvWorker waits only for its own action
- **No episode barrier:** Env finishing immediately starts new task
- **No batch barrier:** Router uses timeout, not straggler waiting

---

### 6. Operation-Specific Queues (v8 NEW)

WebGym shows global FIFO causes GPU starvation: screenshots stuck behind navigation.

**Mandatory queue separation inside EnvWorker:**

| Queue | Purpose | Max Size |
|-------|---------|----------|
| navigate_queue | Page navigation/load | 2 |
| screenshot_queue | Screenshot capture | 4 |
| execute_queue | Action execution | 2 |
| eval_queue | Reward/eval calls | 2 |

**Scheduling rule:** No priority ordering; CPU shared so screenshot work proceeds even if navigation backlog exists.

**Queue admission:** If full → degrade (drop, sample) rather than block.

---

### 7. Ray Implementation Contract ("Legit Infra")

#### 7.1 Actor Layout

**Per CPU node:**
- `N` EnvWorker actors (resource: `{"cpu": 1}`)
- `1` InferenceRouter (MUST be on same node)

**Per GPU node (local VLM):**
- `1` LocalVLMBackend (resource: `{"GPU": 1}`)

**Global:**
- `1` EnvMaster
- `1` Trainer

#### 7.2 Placement (Non-Negotiable)

Use Placement Groups with `STRICT_PACK` or custom resources per node.

**Why:** ObsRef uses local paths; router must read local files.

#### 7.3 Ray-Safe Messaging

**Don't do request/response for backpressure.** `.remote()` returns immediately.

**How EnvWorker waits for action:**
```python
self.action_queue = asyncio.Queue()

def receive_action(self, action):
    if action.epoch != self.epoch or action.step_id != self.expected_step_id:
        return  # DROP
    self.action_queue.put_nowait(action)

async def _wait_for_action(self):
    return await self.action_queue.get()
```

**How Router waits for backend:**
```python
async def _await_ref(self, obj_ref, timeout_s=60.0):
    ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=timeout_s)
    if not ready:
        return None  # Timeout
    return ray.get(ready[0])
```

---

### 8. Legit Infra Details

#### A) CDP Disconnect = State Transition

CDP disconnect should transition EnvWorker to DEGRADED → RESETTING, **not crash the actor**.

```python
async def _handle_cdp_disconnect(self):
    self.state = EnvState.DEGRADED
    self.metrics.record_cdp_disconnect()
    await self._trigger_reset(reason="cdp_disconnect")
```

#### B) Actor Restart Policies

EnvMaster detects flapping nodes and quarantines:
```python
if node.flap_count > FLAP_THRESHOLD:
    self.quarantine_node(node.node_id, duration=300)
```

---

### 9. v8 Metrics (WebGym-Aligned)

| Metric | Description |
|--------|-------------|
| `time_to_action_p50/p95` | ObsReady → ActionReady latency |
| `env_step_time_p50/p95` | Execute → next ObsReady |
| `navigate_queue_depth` | N queue depth |
| `screenshot_queue_depth` | S queue depth |
| `execute_queue_depth` | E queue depth |
| `obs_dropped_router` | Router backpressure drops |
| `screenshots_dropped_env` | Env-side drops |
| `cdp_disconnect` | CDP failures |
| `cpu_utilization_variance` | Burstiness (WebGym Fig.6) |
| `node_quarantine_events` | Flapping nodes |

---

## Rollout Validation (No RL Required)

80% of rollout bugs are **systems/correctness** issues, not learning issues. Validate before training.

### Test 1: Throughput Benchmark with Fake Policy (FASTEST)

**Goal:** Measure steps/sec, episodes/hour, GPU utilization without learning.

**Method:** Replace policy with:
- **Random policy** - uniform action sampler
- **Scripted policy** - click first button, type fixed string
- **Replay policy** - replay recorded successful traces

**Metrics to measure:**
- env step latency (p50/p95/p99)
- action→obs turnaround time
- straggler rate, timeout rate
- reset time distribution
- queue sizes, backpressure events
- CPU utilization and idle gaps

**What it validates:**
- Async batching works
- No global barriers exist
- System saturates hardware

### Test 2: Deterministic Canary Tasks (Correctness)

**Goal:** Test correctness + stability using predictable tasks.

**Method:** Pick 10-50 tasks with known traces (login page, click nav, search). Run for hours.

**Validate:**
- Success rate remains stable
- Reward matches expectations
- No drift across resets

**Detects:**
- CDP reward correctness issues
- Episode boundary bugs
- Action misrouting (epoch/step mismatch)
- Reset contamination / state leakage

### Test 3: Trajectory Integrity (Silent Corruption)

**Goal:** Prove not producing garbage data.

**Invariants to assert (fail hard):**
```
✓ (episode_id, epoch, step_id) monotonic
✓ done=True appears once per episode
✓ reward in bounded range
✓ observation ref exists and readable
✓ timestamps increasing
✓ no action arrives for old epoch
✓ no observation arrives after done
```

**Detects:**
- Out-of-order CDP events
- Late actions landing after reset
- Queue duplication
- Broken idempotency

### Test 4: Synthetic Slowness (Straggler Simulation)

**Goal:** Verify async scheduling under extreme variance.

**Method:** Inject artificial jitter:
- `sleep(0-5s)` randomly before returning obs
- Random "page load stall" mode
- Random "CDP screenshot delay" mode

**Expected (good system):**
- Throughput drops *somewhat*
- Other envs keep moving
- GPU inference stays busy

**Bad signs:**
- Throughput collapse
- Global queue pile-ups
- Starvation (some envs never served)

**This proves no hidden barriers.**

### Test 5: Fault Injection (Chaos Monkey)

**Goal:** Validate recovery and restart logic.

**Inject failures:**
- Kill chromium process
- Drop CDP websocket
- Crash emulator
- Hang a page
- Simulate captcha/block

**Measure:**
- Mean time to recovery
- % episodes lost
- Other workers keep running
- Orchestration remains healthy

### Test 6: The "Yes/No" Async Proof

**Goal:** Quick proof of WebGym-class async.

**Method:** Run 64 env workers where half are forced 10× slower.

**Pass:** Total throughput drops ~2× and stays stable.
**Fail:** Throughput collapses to slowest env speed → hidden barriers exist.

### Rollout System Scorecard

| Category | Metric | Target |
|----------|--------|--------|
| **Throughput** | steps/sec overall | TBD |
| | episodes/hour | TBD |
| | mean episode length | task-dependent |
| **Latency** | env step p50/p95/p99 | <100ms/<500ms/<2s |
| | inference p50/p95/p99 | TBD |
| | obs→action loop p95 | <5s |
| **Utilization** | CPU across nodes | >70% |
| | GPU utilization | >80% (local VLM) |
| | inference idle fraction | <20% |
| **Reliability** | crash rate /hour | <1 |
| | timeout rate /100 eps | <5% |
| | orphaned episode rate | <1% |
| | invalid transitions rejected | log all |

**If scorecard looks good → RL training will work.**
**If scorecard looks bad → RL training will be slow, expensive debugging.**

---

## Key Optimization: Userspace Reboot

**Previous approach**: Full container restart (60-180s)
```bash
docker restart android-world  # Slow: full Android boot
```

**New approach**: Userspace reboot (10-15s)
```bash
adb reboot userspace
# OR
adb shell svc power reboot userspace
```

### Why Userspace Reboot Works

| Aspect | Full Restart | Userspace Reboot |
|--------|--------------|------------------|
| Kernel | Reboots | Stays running |
| System services | All restart | All restart |
| Browser state | Cleared | Cleared |
| Time | 60-180s | 10-15s |
| Android version | Any | 11+ (API 30+) |

**Result**: 6-12x faster reset cycle, same state cleanup.

> This is the Android analogue of WebServ's LXC snapshotting - a systems contribution.

---

## Observation Transport Strategy (v3 NEW)

**Problem**: Raw screenshots through Ray object store cause:
- Serialization overhead (~50ms per 1MB PNG)
- Object store pressure and GC churn
- Memory bloat with many concurrent envs

**Solution**: Reference-based transport - screenshots stay on local disk, only paths traverse Ray.

### ObsRef Pattern

```python
@dataclass
class ObsRef:
    """Lightweight reference to observation data. Traverses Ray."""
    env_id: int
    step_id: int
    screenshot_path: str          # Local path: /tmp/obs/{env_id}/{step_id}.webp
    dom_hash: str                 # For dedup/caching
    prompt: str                   # Text prompt (small, OK to send)
    chromiumrl_signals: dict      # Structured signals (small)
    timestamp: float

@dataclass
class ObsFull:
    """Full observation with screenshot bytes. Used at inference boundary."""
    ref: ObsRef
    screenshot: bytes             # Loaded when needed
```

### Screenshot Handling

```python
class ScreenshotManager:
    """Manages screenshot storage on EnvActor's local filesystem."""

    def __init__(self, env_id: int, base_dir: str = "/tmp/obs"):
        self.env_id = env_id
        self.obs_dir = Path(base_dir) / str(env_id)
        self.obs_dir.mkdir(parents=True, exist_ok=True)

    async def capture_and_store(self, step_id: int, cdp_client) -> str:
        """Capture screenshot, compress, store locally, return path."""
        # Capture as PNG from CDP
        png_data = await cdp_client.capture_screenshot()

        # Downscale if needed (max 1280x720 for VLM)
        if len(png_data) > 500_000:  # 500KB threshold
            png_data = self._downscale(png_data, max_dim=1280)

        # Convert to WebP for 2-3x smaller size
        webp_data = self._to_webp(png_data, quality=85)

        # Store locally
        path = self.obs_dir / f"{step_id}.webp"
        path.write_bytes(webp_data)

        return str(path)

    def cleanup_episode(self):
        """Called after episode ends. Remove old screenshots."""
        shutil.rmtree(self.obs_dir, ignore_errors=True)
        self.obs_dir.mkdir(parents=True, exist_ok=True)
```

### Limits

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Max screenshot size | 500KB | Gemini context limits |
| Max resolution | 1280x720 | VLM sweet spot |
| Format | WebP | 2-3x smaller than PNG |
| Quality | 85 | Negligible visual loss |
| Retention | Per-episode | Cleanup on reset |

### InferenceActor Loading

```python
async def _load_screenshot(self, ref: ObsRef) -> bytes:
    """Load screenshot from local path. Called only when batching."""
    # Note: InferenceActor runs on same node as EnvActor (Ray placement)
    return Path(ref.screenshot_path).read_bytes()
```

---

## Backpressure and Flow Control (v3 NEW)

**Problem**: Without backpressure:
- Fast envs flood the inference queue
- Gemini rate limits cause cascading failures
- Memory grows unbounded

**Solution**: Explicit flow control at every boundary.

### In-Flight Limits

```python
@dataclass
class FlowConfig:
    """Flow control configuration."""
    max_in_flight_per_env: int = 2      # Max pending obs per env
    max_global_in_flight: int = 16       # Max total pending obs
    max_obs_queue_size: int = 32         # InferenceActor queue cap
    max_trajectory_buffer: int = 100     # TrainerActor buffer cap
    gemini_rpm_limit: int = 60           # Requests per minute
    gemini_concurrent: int = 10          # Max concurrent API calls
```

### EnvActor Flow Control

```python
class EnvActor:
    def __init__(self, ...):
        self.in_flight_count = 0
        self.max_in_flight = 2
        self.backpressure_event = asyncio.Event()
        self.backpressure_event.set()  # Initially not blocked

    async def run_episode(self, ...):
        while True:
            # Wait if we have too many in-flight
            if self.in_flight_count >= self.max_in_flight:
                await self.backpressure_event.wait()

            # Submit observation
            self.in_flight_count += 1
            inference_actor.submit_obs.remote(obs_ref)

            # Wait for action
            action_msg = await self.action_queue.get()
            self.in_flight_count -= 1

            # Release backpressure if applicable
            if self.in_flight_count < self.max_in_flight:
                self.backpressure_event.set()

            # ... continue episode
```

### InferenceRouter Queue Limits (v6)

```python
class InferenceRouter:
    def submit_obs(self, obs_ref: ObsRef) -> None:
        """
        Fire-and-forget submission. Drops are recorded in metrics.
        v6 FIX: No bool return - callers can't use it via .remote() anyway.
        """
        if not self.fair_scheduler.submit(obs_ref):
            self.metrics.record_dropped(obs_ref.env_id)
            return

        # Successfully queued - will be batched in _batch_loop
```

### Gemini Rate Limiting

```python
class GeminiRateLimiter:
    """Token bucket rate limiter for Gemini API."""

    def __init__(self, rpm: int = 60, burst: int = 10):
        self.rate = rpm / 60.0  # Tokens per second
        self.burst = burst
        self.tokens = burst
        self.last_update = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
            self.last_update = now

            if self.tokens < 1:
                wait_time = (1 - self.tokens) / self.rate
                await asyncio.sleep(wait_time)
                self.tokens = 0
            else:
                self.tokens -= 1
```

### Fairness Policy

When queue is congested, ensure all envs make progress:

```python
class FairScheduler:
    """Round-robin fairness across envs."""

    def __init__(self, num_envs: int):
        self.env_queues: Dict[int, asyncio.Queue] = {
            i: asyncio.Queue(maxsize=2) for i in range(num_envs)
        }
        self.round_robin = itertools.cycle(range(num_envs))

    def submit(self, obs_ref: ObsRef) -> bool:
        env_queue = self.env_queues[obs_ref.env_id]
        if env_queue.full():
            return False
        env_queue.put_nowait(obs_ref)
        return True

    async def get_batch(self, max_size: int, max_wait_ms: float) -> List[ObsRef]:
        """Fair batch collection - one from each env in round-robin."""
        batch = []
        deadline = time.monotonic() + (max_wait_ms / 1000)

        while len(batch) < max_size and time.monotonic() < deadline:
            for _ in range(len(self.env_queues)):
                env_id = next(self.round_robin)
                try:
                    obs = self.env_queues[env_id].get_nowait()
                    batch.append(obs)
                    if len(batch) >= max_size:
                        break
                except asyncio.QueueEmpty:
                    continue

            if not batch:
                await asyncio.sleep(0.01)  # Brief wait if all queues empty

        return batch
```

---

## GRPO Scheduling (v3 NEW)

**Problem**: GRPO requires K trajectories per task for group advantage computation. Sequential queue doesn't ensure this.

**Solution**: Task-aware scheduler with explicit K-rollout grouping.

### GRPO Configuration

```python
@dataclass
class GRPOConfig:
    """GRPO-specific rollout configuration."""
    k_rollouts: int = 4           # Trajectories per task for advantage
    max_retries: int = 2          # Retry failed episodes
    min_success_rate: float = 0.1 # Skip tasks with <10% success
    difficulty_aware: bool = True # Prioritize medium-difficulty tasks
```

### TaskScheduler for GRPO

```python
class GRPOTaskScheduler:
    """
    Schedules tasks ensuring K rollouts per task.
    Tracks success rates for difficulty-aware sampling.
    """

    def __init__(self, tasks: List[TaskSpec], config: GRPOConfig):
        self.config = config
        self.task_specs = {t.instance_id: t for t in tasks}

        # Per-task state
        self.rollout_counts: Dict[str, int] = defaultdict(int)
        self.success_counts: Dict[str, int] = defaultdict(int)
        self.failure_counts: Dict[str, int] = defaultdict(int)

        # Active task groups (task_id -> list of assigned env_ids)
        self.active_groups: Dict[str, List[int]] = {}

        # Priority queue (difficulty score, task_id)
        self.task_queue: List[Tuple[float, str]] = [
            (0.5, t.instance_id) for t in tasks  # Initial priority 0.5
        ]
        heapq.heapify(self.task_queue)

    def get_next_task(self, env_id: int) -> Optional[TaskSpec]:
        """Get next task for env, respecting GRPO grouping."""

        # First, check if this env is part of an active group
        for task_id, env_ids in self.active_groups.items():
            if env_id in env_ids:
                if self.rollout_counts[task_id] < self.config.k_rollouts:
                    return self.task_specs[task_id]
                else:
                    # Group complete, remove env from group
                    env_ids.remove(env_id)
                    if not env_ids:
                        del self.active_groups[task_id]

        # Find next task from queue
        while self.task_queue:
            _, task_id = heapq.heappop(self.task_queue)

            # Skip if already have enough rollouts
            if self.rollout_counts[task_id] >= self.config.k_rollouts:
                continue

            # Skip if task is too hard (low success rate with enough data)
            total = self.success_counts[task_id] + self.failure_counts[task_id]
            if total >= 3:
                success_rate = self.success_counts[task_id] / total
                if success_rate < self.config.min_success_rate:
                    continue

            # Assign to group
            if task_id not in self.active_groups:
                self.active_groups[task_id] = []
            self.active_groups[task_id].append(env_id)

            return self.task_specs[task_id]

        return None  # All tasks complete

    def record_result(self, task_id: str, success: bool):
        """Record trajectory result, update priority."""
        self.rollout_counts[task_id] += 1

        if success:
            self.success_counts[task_id] += 1
        else:
            self.failure_counts[task_id] += 1

        # Update priority based on difficulty (prefer medium difficulty)
        total = self.success_counts[task_id] + self.failure_counts[task_id]
        if total > 0:
            success_rate = self.success_counts[task_id] / total
            # Priority: tasks with ~50% success rate get highest priority
            # (too easy = boring, too hard = wasted compute)
            difficulty_score = abs(success_rate - 0.5)

            # Re-add to queue if more rollouts needed
            if self.rollout_counts[task_id] < self.config.k_rollouts:
                heapq.heappush(self.task_queue, (difficulty_score, task_id))

    def get_complete_groups(self) -> List[Tuple[str, List[Trajectory]]]:
        """
        Return completed GRPO groups (task_id, trajectories).
        v7 FIX: Fully implemented, not a stub.
        """
        complete = []
        for task_id, trajs in list(self.grpo_groups.items()):
            if len(trajs) >= self.config.k_rollouts:
                # Take exactly K, leave remainder for next group
                complete.append((task_id, trajs[:self.config.k_rollouts]))
                remaining = trajs[self.config.k_rollouts:]
                if remaining:
                    self.grpo_groups[task_id] = remaining
                else:
                    del self.grpo_groups[task_id]
        return complete
```

### Integration with TrainerActor

```python
class TrainerActor:
    def __init__(self, grpo_config: GRPOConfig, ...):
        self.grpo_config = grpo_config
        self.grpo_groups: Dict[str, List[Trajectory]] = {}
        self.ready_groups: asyncio.Queue = asyncio.Queue()

    def submit_trajectory(self, trajectory: Trajectory):
        task_id = trajectory.task_id

        if task_id not in self.grpo_groups:
            self.grpo_groups[task_id] = []

        self.grpo_groups[task_id].append(trajectory)

        # Check if group is complete
        if len(self.grpo_groups[task_id]) >= self.grpo_config.k_rollouts:
            group = self.grpo_groups.pop(task_id)
            self.ready_groups.put_nowait(group)

            # Compute group advantage (for GRPO)
            self._compute_group_advantage(group)

    def _compute_group_advantage(self, group: List[Trajectory]):
        """Compute GRPO advantage: reward - mean(group_rewards)."""
        rewards = [t.final_reward for t in group]
        mean_reward = sum(rewards) / len(rewards)

        for traj in group:
            traj.advantage = traj.final_reward - mean_reward
```

---

## PolicyBackend Abstraction (v4 NEW)

**Problem**: Hardwired Gemini API prevents local VLM inference. Different backends have different batching semantics.

**Solution**: Abstract interface with two implementations.

### PolicyBackend Interface

```python
from abc import ABC, abstractmethod
from typing import List

class PolicyBackend(ABC):
    """
    Abstract interface for policy inference backends.
    v5: Takes ObsFull (with screenshot bytes), not ObsRef.
    Screenshots are loaded by per-node InferenceRouter before calling backend.
    """

    @abstractmethod
    async def infer(self, batch: List[ObsFull]) -> List[str]:
        """
        Run inference on a batch of observations.
        v5: Takes ObsFull (screenshot bytes already loaded).
        Returns action strings.
        """
        pass

    @abstractmethod
    def get_optimal_batch_size(self) -> int:
        """Return optimal batch/concurrency size for this backend."""
        pass

    @abstractmethod
    def get_metrics(self) -> dict:
        """Return backend-specific metrics."""
        pass
```

### GeminiBackend (Remote API)

```python
@ray.remote
class GeminiBackend(PolicyBackend):
    """
    Remote API backend. Batching = concurrent requests (not true GPU batching).
    v5: Takes ObsFull (screenshots already loaded by InferenceRouter).
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        max_concurrent: int = 10,
        rpm_limit: int = 60,
    ):
        self.model = model
        self.max_concurrent = max_concurrent
        self.rate_limiter = GeminiRateLimiter(rpm=rpm_limit)
        self.client = self._init_gemini()

        # Metrics
        self.requests_total = 0
        self.requests_rate_limited = 0
        self.latency_sum_ms = 0.0

    async def infer(self, batch: List[ObsFull]) -> List[str]:
        """
        Concurrent Gemini API calls with rate limiting.
        v5: Takes ObsFull (screenshots already loaded by InferenceRouter).
        """
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def infer_one(obs_full: ObsFull) -> str:
            await self.rate_limiter.acquire()
            async with semaphore:
                start = time.monotonic()
                # v5: Screenshot bytes already loaded by InferenceRouter
                response = await self.client.generate_content_async([
                    obs_full.ref.prompt,
                    Part.from_data(obs_full.screenshot, mime_type="image/webp")
                ])
                self.latency_sum_ms += (time.monotonic() - start) * 1000
                self.requests_total += 1
                return response.text

        return await asyncio.gather(*[infer_one(o) for o in batch])

    def get_optimal_batch_size(self) -> int:
        return self.max_concurrent  # Concurrency, not true batching

    def get_metrics(self) -> dict:
        return {
            "backend": "gemini",
            "requests_total": self.requests_total,
            "requests_rate_limited": self.requests_rate_limited,
            "avg_latency_ms": self.latency_sum_ms / max(1, self.requests_total),
            "api_qps": self.requests_total / max(1, self._uptime_s()),
        }
```

### LocalVLMBackend (Concurrent Local Inference)

```python
@ray.remote(num_gpus=1)
class LocalVLMBackend(PolicyBackend):
    """
    Local GPU backend via vLLM server.

    v5 CLARIFICATION: This sends N concurrent HTTP requests to vLLM.
    The vLLM server MAY batch them internally via continuous batching,
    but we don't control that directly. This is "concurrent local inference,"
    not "true GPU batching" at the request layer.

    True batching would require: (1) batching at tensor level in-process, or
    (2) using vLLM's batch API if available.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        vllm_url: str = "http://localhost:8000/v1",
        max_concurrent: int = 16,
    ):
        self.model = model
        self.vllm_url = vllm_url
        self.max_concurrent = max_concurrent  # Renamed: was max_batch_size
        self.client = AsyncOpenAI(base_url=vllm_url)

        # Metrics
        self.batches_total = 0
        self.tokens_generated = 0
        self.batch_sizes: List[int] = []

    async def infer(self, batch: List[ObsFull]) -> List[str]:
        """
        Concurrent inference via vLLM server.
        v5: Takes ObsFull (screenshots already loaded by InferenceRouter).
        """
        messages_batch = []
        for obs_full in batch:
            screenshot_b64 = base64.b64encode(obs_full.screenshot).decode()
            messages_batch.append([{
                "role": "user",
                "content": [
                    {"type": "text", "text": obs_full.ref.prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{screenshot_b64}"}}
                ]
            }])

        # v5: Concurrent requests - vLLM server may batch internally
        responses = await asyncio.gather(*[
            self.client.chat.completions.create(
                model=self.model,
                messages=msgs,
                max_tokens=1024,
            )
            for msgs in messages_batch
        ])

        self.batches_total += 1
        self.batch_sizes.append(len(batch))

        return [r.choices[0].message.content for r in responses]

    def get_optimal_batch_size(self) -> int:
        return self.max_concurrent  # Concurrency, not true batching

    def get_metrics(self) -> dict:
        avg_batch = sum(self.batch_sizes) / max(1, len(self.batch_sizes))
        return {
            "backend": "local_vlm",
            "batches_total": self.batches_total,
            "avg_concurrent_requests": avg_batch,
            "concurrency_utilization": avg_batch / self.max_concurrent,
            "tokens_generated": self.tokens_generated,
        }
```

### Backend Selection

```python
def create_backend(config: RolloutConfig) -> PolicyBackend:
    """Factory for backend selection."""
    if config.backend == "gemini":
        return GeminiBackend.remote(
            model=config.gemini_model,
            max_concurrent=config.gemini_concurrent,
            rpm_limit=config.gemini_rpm,
        )
    elif config.backend == "local_vlm":
        return LocalVLMBackend.remote(
            model=config.vlm_model,
            vllm_url=config.vllm_url,
            max_batch_size=config.vlm_batch_size,
        )
    else:
        raise ValueError(f"Unknown backend: {config.backend}")
```

---

## Step ID Correctness (v4 NEW)

**Problem**: Without epoch+step_id validation, stale actions cause silent corruption.

### Epoch Tracking

```python
@dataclass
class ObsRef:
    """Observation reference with epoch for staleness detection."""
    env_id: int
    epoch: int                    # ← v4: Incremented on each reset
    step_id: int
    screenshot_path: str
    prompt: str
    chromiumrl_signals: dict
    timestamp: float

@dataclass
class ActionResponse:
    """Action with epoch+step_id for validation."""
    env_id: int
    epoch: int                    # ← v4: Must match env's current epoch
    step_id: int
    action: str
```

### EnvActor Validation

```python
class EnvActor:
    def __init__(self, ...):
        self.epoch = 0              # Incremented on each reset
        self.expected_step_id = 0   # Expected next step
        self.action_queue = asyncio.Queue()

    async def _reset(self, task_spec: TaskSpec) -> ObsRef:
        """Reset increments epoch, invalidating in-flight actions."""
        self.epoch += 1
        self.expected_step_id = 0

        await self._userspace_reboot()
        # ... rest of reset
        return self._get_observation()

    def receive_action(self, action: ActionResponse):
        """Validate epoch+step_id before queueing."""
        # Drop stale actions from previous episodes
        if action.epoch != self.epoch:
            self.metrics.record_stale_action()
            return

        # Drop out-of-order actions
        if action.step_id != self.expected_step_id:
            self.metrics.record_out_of_order_action()
            return

        self.action_queue.put_nowait(action)

    async def run_episode(self, task_spec, inference_actor):
        obs = await self._reset(task_spec)

        while True:
            # Submit with epoch
            inference_actor.submit_obs.remote(ObsRef(
                env_id=self.worker_id,
                epoch=self.epoch,
                step_id=self.expected_step_id,
                screenshot_path=obs.screenshot_path,
                prompt=obs.prompt,
                chromiumrl_signals=obs.signals,
                timestamp=time.time(),
            ))

            # Wait for matching action
            action_msg = await self.action_queue.get()
            self.expected_step_id += 1

            # ... execute action
```

---

## Components (v4)

### 1. EnvActor (Ray Actor, CPU-bound)

Each actor owns a **long-running** Android emulator. **Never blocks on inference. Validates epoch+step_id.**

```python
@ray.remote(resources={"env_lock": 1})
class EnvActor:
    """
    Async environment actor with epoch tracking.
    Validates actions before consuming to prevent corruption.
    """

    def __init__(self, worker_id: int, android_container: str, cdp_port: int):
        self.worker_id = worker_id
        self.android_container = android_container
        self.cdp_port = cdp_port
        self.action_queue = asyncio.Queue()
        self.epoch = 0              # v4: Episode counter
        self.expected_step_id = 0   # v4: Expected next step

    async def run_episode(self, task_spec: TaskSpec, inference_actor) -> Trajectory:
        """Run full episode with epoch+step_id tracking."""
        turns = []

        # Reset increments epoch
        obs = await self._reset(task_spec)

        while True:
            # Submit observation with epoch
            inference_actor.submit_obs.remote(
                ObsRef(
                    env_id=self.worker_id,
                    epoch=self.epoch,
                    step_id=self.expected_step_id,
                    screenshot_path=obs.screenshot_path,
                    prompt=obs.prompt,
                    chromiumrl_signals=obs.signals,
                    timestamp=time.time(),
                )
            )

            # Poll for action (already validated by receive_action)
            action_msg = await self.action_queue.get()
            self.expected_step_id += 1
            action = action_msg.action

            # Execute action
            next_obs, reward, done, info = await self._step(action)

            turns.append({
                "observation": obs,
                "action": action,
                "reward": reward,
                "info": info,
            })

            # Early termination checks
            if self._should_abort(info):
                done = True
                info["early_termination"] = True

            if done:
                break

            obs = next_obs
            # v6 FIX: Removed self.step_id += 1 (undefined variable)
            # expected_step_id is already incremented after action received

        return Trajectory(
            task_id=task_spec.instance_id,
            turns=turns,
            final_reward=reward,
            success=info.get("success", False),
        )

    def receive_action(self, action_msg: ActionResponse):
        """
        Called by InferenceRouter to deliver action. Non-blocking.
        v5 FIX: Validation is ALWAYS done here - no inconsistency.
        """
        # v5: Validate epoch+step_id BEFORE queueing
        if action_msg.epoch != self.epoch:
            self.metrics.record_stale_action()
            return  # Drop stale action from previous episode

        if action_msg.step_id != self.expected_step_id:
            self.metrics.record_out_of_order_action()
            return  # Drop out-of-order action

        self.action_queue.put_nowait(action_msg)

    def _should_abort(self, info: dict) -> bool:
        """Early termination: abort hopeless episodes before reboot."""
        return (
            info.get("console_error") or
            info.get("http_5xx") or
            info.get("dom_stuck") or
            info.get("repeated_state_hash")
        )

    async def _reset(self, task_spec: TaskSpec) -> Observation:
        """Reset via userspace reboot (10-15s)."""
        await self._userspace_reboot()
        await self._start_task_container(task_spec)
        await self._reconnect_cdp()
        await self._navigate_with_warmup(task_spec.url)
        return await self._get_observation()

    async def _userspace_reboot(self):
        """Userspace reboot instead of container restart."""
        proc = await asyncio.create_subprocess_exec(
            "adb", "-s", f"localhost:{self.adb_port}",
            "reboot", "userspace"
        )
        await proc.wait()
        await self._wait_for_device_ready(timeout=20)
```

### 2. InferenceRouter (Ray Actor, HOT PATH, Per-Node)

**Critical: This is the hot path. One per node. Loads screenshots locally. v6: Version-safe async pattern.**

```python
@ray.remote
class InferenceRouter:
    """
    HOT PATH: Per-node router that loads screenshots locally.
    v6: Uses asyncio.to_thread(ray.wait, ...) for version-safe async.

    Each node has one InferenceRouter colocated with its EnvActors.
    Screenshots stay on local disk, never traverse Ray.
    """

    def __init__(
        self,
        node_id: int,
        backend: ray.actor.ActorHandle,   # Shared (Gemini) or per-node (LocalVLM)
        env_ids: List[int],               # EnvActors on this node
        max_batch_wait_ms: float = 50.0,
        max_queue_per_env: int = 2,       # Backpressure
    ):
        self.node_id = node_id
        self.backend = backend
        self.max_batch_wait_ms = max_batch_wait_ms

        # Per-env fair scheduler with maxsize
        self.fair_scheduler = FairScheduler(env_ids, max_queue_per_env)

        self.env_actors: Dict[int, ray.actor.ActorHandle] = {}
        self.metrics = InferenceMetrics()

        # Start batch processing loop
        self._running = True
        asyncio.create_task(self._batch_loop())

    def register_env(self, env_id: int, actor_handle):
        """Register EnvActor for action routing."""
        self.env_actors[env_id] = actor_handle

    def submit_obs(self, obs: ObsRef) -> None:
        """
        Fire-and-forget submission. Drops are recorded in metrics.
        v6 FIX: No bool return - callers can't use it via .remote() anyway.
        """
        if not self.fair_scheduler.submit(obs):
            self.metrics.record_dropped(obs.env_id)
            return

    async def _await_ref(self, obj_ref: ray.ObjectRef, timeout_s: float = 60.0) -> Optional[Any]:
        """
        Await Ray ObjectRef with timeout. Returns None on timeout.
        v7 FIX: Prevents indefinite hangs from backend stalls.
        """
        ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=timeout_s)
        if not ready:
            self.metrics.record_backend_timeout()
            return None
        return ray.get(ready[0])

    async def _batch_loop(self):
        """Main loop: collect obs → load screenshots → infer → dispatch."""
        while self._running:
            # Collect via FairScheduler (round-robin fairness)
            batch_refs = await self.fair_scheduler.get_batch(
                max_size=8,
                max_wait_ms=self.max_batch_wait_ms
            )
            if not batch_refs:
                continue

            # Load screenshots locally (guaranteed same node)
            batch_full = []
            for ref in batch_refs:
                screenshot = Path(ref.screenshot_path).read_bytes()
                batch_full.append(ObsFull(ref=ref, screenshot=screenshot))

            # v7 FIX: Timeout-safe async with NOOP fallback
            actions = await self._await_ref(self.backend.infer.remote(batch_full), timeout_s=60.0)
            if actions is None:
                # Backend timed out - return NOOP for all pending obs
                actions = ["NOOP"] * len(batch_full)
                self.metrics.record_batch_timeout(len(batch_full))

            # Dispatch actions back to EnvActors (non-blocking)
            for obs_full, action in zip(batch_full, actions):
                ref = obs_full.ref
                actor = self.env_actors.get(ref.env_id)
                if actor:
                    actor.receive_action.remote(
                        ActionResponse(
                            env_id=ref.env_id,
                            epoch=ref.epoch,
                            step_id=ref.step_id,
                            action=action,
                        )
                    )

            self.metrics.record_batch(len(batch_full))
```

### FairScheduler (v7 Optimized)

```python
class FairScheduler:
    """
    Round-robin fairness across envs with per-env backpressure.
    v7: Tracks non-empty queues to avoid O(N) scanning at scale.
    """

    def __init__(self, env_ids: List[int], max_queue_per_env: int = 2):
        self.env_queues: Dict[int, asyncio.Queue] = {
            env_id: asyncio.Queue(maxsize=max_queue_per_env)
            for env_id in env_ids
        }
        self.env_ids = env_ids
        self.non_empty_envs: Set[int] = set()  # v7: Track non-empty queues

    def submit(self, obs_ref: ObsRef) -> bool:
        """Submit observation. Returns False if env queue is full."""
        env_queue = self.env_queues.get(obs_ref.env_id)
        if env_queue is None:
            return False
        if env_queue.full():
            return False
        env_queue.put_nowait(obs_ref)
        self.non_empty_envs.add(obs_ref.env_id)  # v7: Mark as non-empty
        return True

    async def get_batch(self, max_size: int, max_wait_ms: float) -> List[ObsRef]:
        """
        Fair batch collection from non-empty queues only.
        v7 FIX: O(active) instead of O(N) - scales to 40+ envs.
        """
        batch = []
        deadline = time.monotonic() + (max_wait_ms / 1000)

        while len(batch) < max_size and time.monotonic() < deadline:
            collected_this_round = 0

            # v7: Only iterate non-empty queues
            for env_id in list(self.non_empty_envs):
                queue = self.env_queues[env_id]
                if queue.empty():
                    self.non_empty_envs.discard(env_id)
                    continue

                batch.append(queue.get_nowait())
                collected_this_round += 1
                if len(batch) >= max_size:
                    break

            # If no obs from any env, wait briefly
            if collected_this_round == 0 and len(batch) < max_size:
                await asyncio.sleep(0.005)

        return batch
```

### 3. TrainerActor (Ray Actor, COLD PATH)

**Separated from inference. Batch-oriented. v5: Fixed flush cleanup using ray.wait().**

```python
@ray.remote
class TrainerActor:
    """
    COLD PATH: Trajectory buffering, GRPO grouping, parquet writing.
    v5: Fixed flush cleanup using ray.wait() instead of ray.get(timeout=0).
    """

    def __init__(
        self,
        output_dir: str = "output/trajectories",
        grpo_group_size: int = 4,
        buffer_flush_size: int = 100,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.grpo_group_size = grpo_group_size
        self.buffer_flush_size = buffer_flush_size

        self.trajectory_buffer: List[Trajectory] = []
        self.grpo_groups: Dict[str, List[Trajectory]] = {}
        self.metrics = RolloutMetrics()
        self._pending_flushes: List[ray.ObjectRef] = []

    def submit_trajectory(self, trajectory: Trajectory):
        """
        Fire-and-forget trajectory submission.
        Called by EnvActor, never blocks the caller.
        """
        self.trajectory_buffer.append(trajectory)
        self.metrics.record_trajectory(trajectory)

        # Group for GRPO
        task_id = trajectory.task_id
        if task_id not in self.grpo_groups:
            self.grpo_groups[task_id] = []
        self.grpo_groups[task_id].append(trajectory)

        # Trigger flush if buffer full
        if len(self.trajectory_buffer) >= self.buffer_flush_size:
            self._trigger_flush()

    def _trigger_flush(self):
        """v5: Spawn Ray task for parquet write with correct cleanup."""
        trajectories = self.trajectory_buffer.copy()
        self.trajectory_buffer.clear()

        # Ray task offload - works in sync context
        output_file = str(self.output_dir / f"trajectories_{int(time.time())}.parquet")
        flush_ref = _write_parquet_task.remote(trajectories, output_file)
        self._pending_flushes.append(flush_ref)

        # v5 FIX: Use ray.wait() to poll without exception
        # ray.get(timeout=0) THROWS GetTimeoutError if not ready!
        ready, pending = ray.wait(self._pending_flushes, timeout=0)
        self._pending_flushes = list(pending)

        # Optionally log completed flushes
        for ref in ready:
            self.metrics.record_flush_complete()

    def get_metrics(self) -> RolloutMetrics:
        """Called by coordinator for reporting."""
        return self.metrics


@ray.remote
def _write_parquet_task(trajectories: List[Trajectory], output_file: str) -> bool:
    """
    Standalone Ray task for parquet writing.
    Runs on any available worker, doesn't block TrainerActor.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Convert trajectories to Arrow table
    records = [t.to_dict() for t in trajectories]
    table = pa.Table.from_pylist(records)
    pq.write_table(table, output_file)
    return True
```

### 4. RolloutCoordinator (Orchestrator)

**No `ray.get()` in hot loops. v6: Per-node routing with explicit worker_id mapping.**

```python
class RolloutCoordinator:
    """
    Orchestrates async rollouts. No blocking in hot path.
    v6: Explicit worker_id mapping, per-node LocalVLM backend option.
    """

    def __init__(self, config: RolloutConfig, workers_per_node: int = 2):
        self.config = config
        self.workers_per_node = workers_per_node

        ray.init(address="auto")

        # v6: worker_id-keyed maps (not list indices)
        self.env_actor_map: Dict[int, ray.actor.ActorHandle] = {}
        self.env_to_router: Dict[int, ray.actor.ActorHandle] = {}
        self.inference_routers: List[ray.actor.ActorHandle] = []

        nodes = ray.nodes()
        for node_idx, node in enumerate(nodes):
            node_id = node["NodeID"]

            # EnvActor IDs for this node
            env_ids = list(range(
                node_idx * workers_per_node,
                (node_idx + 1) * workers_per_node
            ))

            # v6: Backend placement depends on mode
            if config.backend == "local_vlm":
                # LocalVLM: Create per-node backend to avoid cross-node traffic
                backend = LocalVLMBackend.options(
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=False
                    ),
                    num_gpus=1,
                ).remote(
                    model=config.vlm_model,
                    vllm_url=config.vllm_url,
                )
            else:
                # Gemini: Shared backend (first node creates, others reuse)
                if node_idx == 0:
                    self._shared_backend = GeminiBackend.remote(
                        model=config.gemini_model,
                        max_concurrent=config.gemini_concurrent,
                    )
                backend = self._shared_backend

            # Create InferenceRouter on this node
            router = InferenceRouter.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id, soft=False
                )
            ).remote(
                node_id=node_idx,
                backend=backend,
                env_ids=env_ids,
            )
            self.inference_routers.append(router)

            # Create EnvActors on this node
            for env_id in env_ids:
                actor = EnvActor.options(
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=False
                    )
                ).remote(
                    worker_id=env_id,
                    android_container=f"android-sidecar-{env_id}",
                    cdp_port=9224 + env_id,
                )
                # v6 FIX: Map by explicit worker_id, not list index
                self.env_actor_map[env_id] = actor
                self.env_to_router[env_id] = router

                # Register with THIS NODE's router
                router.register_env.remote(env_id, actor)

        # Create trainer (can be anywhere)
        self.trainer_actor = TrainerActor.remote()

    async def _await_ref(self, obj_ref: ray.ObjectRef):
        """v6: Version-safe async wait."""
        ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=None)
        return ray.get(ready[0])

    async def run(self, task_specs: List[TaskSpec]):
        """Run parallel rollouts. Fully async."""
        task_queue = asyncio.Queue()
        for spec in task_specs:
            await task_queue.put(spec)

        # v6 FIX: Use worker_id-keyed map
        workers = [
            self._worker_loop(env_id, actor, self.env_to_router[env_id], task_queue)
            for env_id, actor in self.env_actor_map.items()
        ]

        await asyncio.gather(*workers)

    async def _worker_loop(self, env_id: int, actor, router, task_queue: asyncio.Queue):
        """Single worker loop. Never blocks on other actors."""
        while not task_queue.empty():
            try:
                task_spec = await asyncio.wait_for(
                    task_queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue

            # Run episode (uses its node's router)
            trajectory_ref = actor.run_episode.remote(task_spec, router)

            # v6 FIX: Version-safe async wait
            trajectory = await self._await_ref(trajectory_ref)

            # Fire-and-forget trajectory submission
            self.trainer_actor.submit_trajectory.remote(trajectory)
```

---

## Message Types (v4)

```python
@dataclass
class ObsRef:
    """Lightweight observation reference. Traverses Ray (small payload)."""
    env_id: int
    epoch: int                    # v4: Episode counter for staleness detection
    step_id: int
    screenshot_path: str          # Local path, NOT bytes
    dom_hash: str
    prompt: str
    chromiumrl_signals: dict
    timestamp: float

@dataclass
class ObsFull:
    """Full observation with screenshot. Created at inference boundary."""
    ref: ObsRef
    screenshot: bytes             # Loaded only when needed

@dataclass
class ActionResponse:
    """Action from inference. Routed back to env."""
    env_id: int
    epoch: int                    # v4: Must match env's current epoch
    step_id: int
    action: str

@dataclass
class Trajectory:
    """Complete episode with GRPO advantage."""
    task_id: str
    epoch: int                    # v4: Episode epoch for debugging
    turns: List[dict]
    final_reward: float
    reward_bundle: Optional[RewardBundle]
    success: bool
    duration_s: float
    advantage: Optional[float] = None  # Set by GRPO grouping

    def to_dict(self) -> dict:
        """Serialize for parquet storage."""
        return {
            "task_id": self.task_id,
            "epoch": self.epoch,
            "turns": json.dumps(self.turns),
            "final_reward": self.final_reward,
            "success": self.success,
            "duration_s": self.duration_s,
            "advantage": self.advantage,
        }

@dataclass
class RolloutMetrics:
    """Performance metrics. v7: Added timeout metrics."""
    trajectories_completed: int = 0
    trajectories_per_hour: float = 0.0
    avg_episode_length: float = 0.0
    avg_reset_time_s: float = 0.0
    avg_inference_latency_ms: float = 0.0
    avg_obs_serialize_ms: float = 0.0
    concurrency_utilization: float = 0.0
    backpressure_events: int = 0
    obs_dropped: int = 0                   # FairScheduler drops
    success_rate: float = 0.0
    # Staleness tracking
    stale_actions_dropped: int = 0
    out_of_order_actions_dropped: int = 0
    # v7: Timeout tracking
    backend_timeouts: int = 0              # v7: Individual ref timeouts
    batch_timeouts: int = 0                # v7: Full batch timeouts (NOOP returned)
    # Backend-specific
    backend_type: str = ""
    backend_metrics: dict = field(default_factory=dict)
```

---

## New Files to Create (v7)

```
swe_rl/rollout/
├── __init__.py
├── env_actor.py          # EnvActor (async, epoch tracking, validated receive_action)
├── inference_router.py   # v5: InferenceRouter (per-node, FairScheduler, loads screenshots)
├── trainer_actor.py      # TrainerActor (COLD PATH, ray.wait() flush cleanup)
├── coordinator.py        # RolloutCoordinator (per-node routing, NodeAffinity)
├── messages.py           # ObsRef, ObsFull, ActionResponse, Trajectory (with epoch)
├── metrics.py            # RolloutMetrics (staleness + backend metrics)
├── flow_control.py       # FlowConfig, GeminiRateLimiter, FairScheduler (v5: wired)
├── grpo_scheduler.py     # GRPOConfig, GRPOTaskScheduler
├── screenshot.py         # ScreenshotManager
├── policy_backend.py     # PolicyBackend (takes ObsFull), GeminiBackend, LocalVLMBackend
├── config.py             # RolloutConfig with backend selection
└── cli.py                # CLI: swe-rl rollout --workers 4 --backend gemini
```

---

## Implementation Phases (v7)

### Phase 1: Userspace Reboot
- Add `adb reboot userspace` to existing generator
- Measure reset time (target: 10-15s)
- Verify CDP reconnection

**Validation:**
```bash
docker exec android-world adb reboot userspace
# Should complete in ~15s
```

### Phase 2: Message Types + Epoch Tracking
- Implement `ObsRef`, `ActionResponse` with epoch field
- Implement `ObsFull` (ref + screenshot bytes)
- Implement `Trajectory` with epoch and `to_dict()`
- Add `RolloutConfig` dataclass with backend selection
- **Measure: Verify epoch increments on reset**

**Files:**
- `swe_rl/rollout/messages.py`
- `swe_rl/rollout/config.py`

### Phase 3: Observation Transport
- Implement `ScreenshotManager` with WebP compression
- Add screenshot downscaling (max 1280x720)
- **Measure: obs serialization time should drop >50%**

**Files:**
- `swe_rl/rollout/screenshot.py`

### Phase 4: PolicyBackend Abstraction
- Implement `PolicyBackend` ABC interface (takes `ObsFull`)
- Implement `GeminiBackend` with rate limiting
- Implement `LocalVLMBackend` (concurrent requests, not "true batching")
- Add `create_backend()` factory function
- **Measure: Both backends produce valid actions**

**Files:**
- `swe_rl/rollout/policy_backend.py`

### Phase 5: InferenceRouter + FairScheduler (v7 UPDATED)
- Create `InferenceRouter` (per-node, HOT PATH)
- Wire `FairScheduler` with per-env queues and maxsize
- Load screenshots locally before calling backend
- Use `asyncio.to_thread(ray.wait, ...)` with timeout (v7)
- Fire-and-forget `submit_obs()` with metrics-only drops
- v7: FairScheduler tracks non-empty queues (O(active) not O(N))
- v7: Add NOOP fallback on backend timeout
- **Measure: Verify screenshot locality + timeout handling**

**Files:**
- `swe_rl/rollout/inference_router.py`
- `swe_rl/rollout/flow_control.py` (FairScheduler)

### Phase 6: Backpressure + Rate Limiting
- Implement `FlowConfig` with limits
- Move `GeminiRateLimiter` to flow_control.py
- EnvActor in-flight tracking
- Verify backpressure metrics

**Files:**
- `swe_rl/rollout/flow_control.py`

### Phase 7: EnvActor with Epoch Validation
- Create `EnvActor` with epoch tracking
- Validate epoch+step_id in `receive_action()` - ALWAYS
- Drop stale/out-of-order actions with metrics
- Early termination hooks
- Scale to 4 workers

**Files:**
- `swe_rl/rollout/env_actor.py`
- `swe_rl/rollout/metrics.py` (staleness counters)
- Modify `docker-compose.ray.yml` (add sidecars)

### Phase 8: TrainerActor with ray.wait() Flush (v5 FIX)
- Create `TrainerActor` (cold path)
- Implement `_trigger_flush()` with Ray task offload
- Use `ray.wait(timeout=0)` for cleanup - NOT `ray.get(timeout=0)`
- GRPO grouping and advantage computation

**Files:**
- `swe_rl/rollout/trainer_actor.py`
- `swe_rl/rollout/grpo_scheduler.py`

### Phase 9: Coordinator with Per-Node Routing (v7 UPDATED)
- Create `RolloutCoordinator` with per-node InferenceRouters
- Use `NodeAffinitySchedulingStrategy` for placement
- Explicit worker_id mapping (not enumerate index)
- Per-node LocalVLM backend for GPU mode
- v7: Hard placement invariant assertion for LocalVLM
- v7: Timeout-safe `_await_ref()` with NOOP fallback
- Add CLI: `swe-rl rollout --workers 4 --backend gemini`
- Metrics integration with backend-specific + timeout stats

**Files:**
- `swe_rl/rollout/coordinator.py`
- `swe_rl/rollout/cli.py`

### Phase 10: GRPO Training Loop Integration (v7 NEW)
- Wire `GRPOTaskScheduler.get_complete_groups()` to training loop
- TrainerActor exposes `get_ready_grpo_groups()` method
- Coordinator calls training loop when K rollouts ready
- Compute group advantage before training step
- **Measure: Verify K rollouts per task, correct advantage computation**

**Files:**
- `swe_rl/rollout/grpo_scheduler.py`
- `swe_rl/rollout/trainer_actor.py`

---

## Success Metrics (v7)

### Core Metrics

| Metric | Current | Phase 5 | Phase 9 |
|--------|---------|---------|---------|
| Reset time | 60-180s | 10-15s | 10-15s |
| Obs serialization | ~50ms | ~10ms | ~10ms |
| Steps/sec | ~0.1 | ~0.3 | ~0.5 |
| Trajectories/hour | ~2 | ~8 | 20-30 |
| Workers | 1 | 1 | 4-8 |
| Concurrency utilization | 0% | 50% | 80%+ |
| Obs dropped (backpressure) | N/A | <5% | <1% |

### v7: Correctness Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| Stale actions dropped | <1% | Actions from previous epochs |
| Out-of-order actions | <0.1% | Actions with wrong step_id |
| Epoch validation rate | 100% | All actions validated in receive_action() |
| Cross-node file reads | 0 | InferenceRouter on same node as EnvActors |
| Cross-node image payloads | 0 | LocalVLM backend per GPU node |
| Backend timeouts | <0.1% | v7: Backend stall detection |
| Batch timeouts (NOOP) | <0.01% | v7: Full batch failures |

### v6: Backend-Specific Metrics

**Gemini Backend (Shared, Concurrent Remote Requests):**

| Metric | Target |
|--------|--------|
| API QPS | 1-2 (rate limited) |
| Avg latency | 500-1500ms |
| Rate limit hits | <10% |
| Concurrent requests | 10 |

**Local VLM Backend (Per-Node, Concurrent Local Requests):**

| Metric | Target |
|--------|--------|
| Concurrency utilization | >80% |
| Avg concurrent requests | 12-16 |
| Tokens/sec | 100-200 (depends on vLLM server) |
| Cross-node traffic | 0 (v6: colocated) |

---

## Comparison to Related Work (v8)

| System | Async Envs | Browser-native | Fast Reset | Obs Transport | GRPO | Epoch Tracking | Switchable Backend | Per-Node Routing | Per-Node GPU | Timeout | State Machines | No Barriers | Op Queues | Android | Ray |
|--------|-----------|----------------|------------|---------------|------|----------------|-------------------|------------------|--------------|---------|----------------|-------------|-----------|---------|-----|
| RLlib | Partial | No | No | No | No | No | No | No | No | No | No | No | No | No | Yes |
| BrowserGym | No | No | No | No | No | No | No | No | No | No | No | No | No | No | Partial |
| WebArena | No | No | No | No | No | No | No | No | No | No | No | No | No | No | No |
| WebGym | **Yes** | Partial | No | Partial | No | No | No | No | No | No | No | **Yes** | **Yes** | No | No |
| **SWE-RL v8** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** |

**v8 adds WebGym-style semantics:**
1. ✅ Full state machines (EnvWorker 8 states, InferenceRouter 5 states, EnvMaster 3 states)
2. ✅ No step barrier (each env waits only on own action)
3. ✅ No episode barrier (immediate slot reassignment)
4. ✅ No batch barrier (`max_wait_ms OR max_batch_size`)
5. ✅ Operation-specific queues (N/S/E/R)
6. ✅ CDP disconnect as state transition (not exception)
7. ✅ Actor restart policies + node quarantine
8. ✅ WebGym-aligned metrics (burstiness tracking)

**v7 addressed** (still valid):
- Backend timeout + NOOP fallback (prevents indefinite hangs)
- Hard placement invariant for LocalVLM (runtime assertion)
- FairScheduler O(active) not O(N) (non-empty queue tracking)
- GRPO `get_complete_groups()` fully implemented

**v6 addressed** (still valid):
- Version-safe async (`asyncio.to_thread(ray.wait, ...)`)
- Fire-and-forget backpressure
- Explicit worker_id mapping
- Per-node LocalVLM placement

**v5 addressed** (still valid):
- Per-node InferenceRouter (screenshot locality)
- Epoch+step_id validation
- Switchable PolicyBackend
- `ray.wait()` for flush cleanup

---

## Anti-Patterns to Avoid

### Don't do this:
```python
# BAD: Blocking in hot loop
action = ray.get(self.learner.get_action.remote(obs))
```

### Do this:
```python
# GOOD: Non-blocking push + async wait
inference_router.submit_obs.remote(obs)
action = await self.action_queue.get()
```

### Don't do this:
```python
# BAD: Blocking trajectory submit
ray.get(self.learner.add_trajectory.remote(traj))
```

### Do this:
```python
# GOOD: Fire-and-forget
trainer_actor.submit_trajectory.remote(traj)
```

### Don't do this (v7 FIX):
```python
# BAD: No timeout - one stalled backend poisons all throughput
async def _await_ref(self, obj_ref):
    ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=None)
    return ray.get(ready[0])  # Hangs forever if backend stalls!
```

### Do this (v7 FIX):
```python
# GOOD: Timeout with NOOP fallback
async def _await_ref(self, obj_ref, timeout_s=60.0):
    ready, _ = await asyncio.to_thread(ray.wait, [obj_ref], timeout=timeout_s)
    if not ready:
        self.metrics.record_backend_timeout()
        return None  # Caller returns NOOP
    return ray.get(ready[0])
```

### Don't do this (v7 FIX):
```python
# BAD: Scans all 40 queues even when only 5 have data
for env_id in self.env_ids:  # O(N) every batch!
    try:
        obs = self.env_queues[env_id].get_nowait()
```

### Do this (v7 FIX):
```python
# GOOD: Only iterate non-empty queues - O(active)
for env_id in list(self.non_empty_envs):
    queue = self.env_queues[env_id]
    if queue.empty():
        self.non_empty_envs.discard(env_id)
        continue
    batch.append(queue.get_nowait())
```

### Don't do this (v5 FIX):
```python
# BAD: ray.get(timeout=0) throws GetTimeoutError if not ready!
self._pending_flushes = [
    ref for ref in self._pending_flushes
    if not ray.get(ref, timeout=0)  # THROWS!
]
```

### Do this (v5 FIX):
```python
# GOOD: ray.wait() returns ready/pending without exception
ready, pending = ray.wait(self._pending_flushes, timeout=0)
self._pending_flushes = list(pending)
```

### Don't do this (v5 FIX):
```python
# BAD: Assumes file paths work across nodes
async def _load_screenshot(self, ref: ObsRef) -> bytes:
    return Path(ref.screenshot_path).read_bytes()  # BREAKS cross-node!
```

### Do this (v5 FIX):
```python
# GOOD: Per-node InferenceRouter loads screenshots locally
# InferenceRouter is colocated with EnvActors via NodeAffinitySchedulingStrategy
screenshot = Path(ref.screenshot_path).read_bytes()  # Guaranteed local
```

### Don't do this:
```python
# BAD: Consuming actions without epoch validation
def receive_action(self, action):
    self.action_queue.put_nowait(action)  # Stale actions corrupt state!
```

### Do this:
```python
# GOOD: ALWAYS validate epoch+step_id before consuming
def receive_action(self, action):
    if action.epoch != self.epoch:
        return  # Drop stale
    if action.step_id != self.expected_step_id:
        return  # Drop out-of-order
    self.action_queue.put_nowait(action)
```

### Don't do this (v6 FIX):
```python
# BAD: submit_obs returns bool but callers can't use it
def submit_obs(self, obs: ObsRef) -> bool:
    if queue_full:
        return False  # Caller can't await this via .remote()
    return True
```

### Do this (v6 FIX):
```python
# GOOD: Fire-and-forget with metrics-only tracking
def submit_obs(self, obs: ObsRef) -> None:
    if not self.fair_scheduler.submit(obs):
        self.metrics.record_dropped(obs.env_id)
        return
```

### Don't do this (v6 FIX):
```python
# BAD: Using enumerate index as worker_id
for i, actor in enumerate(self.env_actors):
    env_to_router[i] = router  # i is list index, not worker_id!
```

### Do this (v6 FIX):
```python
# GOOD: Explicit worker_id mapping during creation
self.env_actor_map[env_id] = actor
self.env_to_router[env_id] = router
# Use: for env_id, actor in self.env_actor_map.items()
```

### Don't do this (v6 FIX):
```python
# BAD: Shared LocalVLM backend causes cross-node traffic
self.backend = LocalVLMBackend.remote()  # One for all nodes
# Every node sends base64 images to this backend!
```

### Do this (v6 FIX):
```python
# GOOD: Per-node LocalVLM backend
if config.backend == "local_vlm":
    backend = LocalVLMBackend.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id),
        num_gpus=1,
    ).remote()  # Each node has its own
```

### Don't do this (v5 NAMING):
```python
# BAD: Misleading documentation
class LocalVLMBackend:
    """True GPU microbatching."""  # NOT TRUE - it's concurrent HTTP requests
```

### Do this (v5 NAMING):
```python
# GOOD: Accurate documentation
class LocalVLMBackend:
    """
    Concurrent local inference via vLLM server.
    vLLM server MAY batch internally, but we don't control that.
    """
```

---

## References

- Lu et al., "WebServ: Browser-Server Environment for RL Web Agents," 2025
- Espeholt et al., "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures," 2018
- Espeholt et al., "SEED RL: Scalable and Efficient Deep-RL with Accelerated Central Inference," 2020
- BrowserGym (ServiceNow Research 2024) - github.com/ServiceNow/BrowserGym
- Android Userspace Reboot - source.android.com/docs/core/architecture/userspace-reboot
