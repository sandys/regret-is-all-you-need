# SWE-RL: Dense Reward Signals for Training Code Agents

## The Problem: RL for Code is Blocked by Sparse Rewards

Current code agents (SWE-agent, Devin, OpenHands) rely on prompting and fine-tuning. RL training remains largely unexplored because **reward signals are sparse and binary**:

```
Agent generates patch → Run tests → Pass (1.0) or Fail (0.0)
```

This creates fundamental obstacles:
- **No gradient for "almost right"** - A patch that's 90% correct gets the same reward (zero) as one that's completely wrong
- **No signal for quality** - A fix that passes tests but tanks performance scores identically to an optimal solution
- **Slow learning** - Agents need millions of attempts to stumble onto working solutions

**Foundation model companies have hit this wall.** RL works for games (dense rewards every frame) and RLHF (human feedback on every response), but code tasks give feedback only at episode end.

## Our Solution: Browser Observation for Dense, Multi-Signal Rewards

We instrument a real browser (WootzApp with **ChromiumRL**) to observe agent behavior and extract **continuous reward signals** at every step:

| Signal | What It Measures | Why It Matters |
|--------|------------------|----------------|
| **ChromiumRL** (9 dimensions) | Layout timing, CLS, paint time, GPU memory, LCP | Captures *how well* code performs, not just correctness |
| **Visual (SSIM)** | Screenshot similarity to reference | Catches rendering regressions tests miss |
| **Semantic** (6 dimensions) | Accessibility tree structure | Ensures fixes don't break screen readers |
| **Patch Similarity** | Diff distance to gold solution | Smooth gradient toward correct answer |
| **Test Outcome** | Pass/fail | Ground truth, but now just one signal of five |

**The key insight:** Tests tell you *if* code works. Browser observation tells you *how well* it works.

```python
# Instead of binary reward:
reward = 1.0 if tests_pass else 0.0

# SWE-RL computes:
reward = (
    0.10 * visual_similarity +      # Does it look right?
    0.15 * semantic_score +         # Is it accessible?
    0.15 * chromiumrl_score +       # Is it performant?
    0.20 * patch_similarity +       # How close to gold?
    0.40 * test_outcome             # Do tests pass?
)
```

A patch that fixes the bug but regresses performance scores 0.55, not 1.0. A patch that's visually correct but fails one test scores 0.45, not 0.0. **This is the dense signal RL needs.**

## ChromiumRL: 9-Dimensional Performance Rewards

ChromiumRL is a custom Chrome DevTools Protocol domain we embedded in WootzApp. It exposes browser internals as reward signals:

```python
# From swe_rl/rewards/chromiumrl.py
signals = {
    'layout_timing': 38,      # ms for DOM layout
    'style_recalc': 12,       # ms for CSS recalculation
    'paint_time': 90,         # ms to render frame
    'cls_score': 0.05,        # Cumulative Layout Shift
    'gpu_memory': 35,         # MB GPU usage
    'compositor_layers': 12,  # Layer count
    'touch_fidelity': 0.98,   # Input responsiveness
    'dom_depth': 15,          # Tree depth
    'lcp': 1200,              # Largest Contentful Paint (ms)
}
```

Each signal is **independently optimizable**. An agent can learn that:
- Reducing `layout_timing` improves reward
- Lower `cls_score` means less visual jank
- Fewer `compositor_layers` means faster rendering

This creates a **9-dimensional optimization landscape** instead of a binary pass/fail cliff.

## Why Foundation Model Companies Should Care

### 1. Train Agents That Write *Performant* Code, Not Just Correct Code

Current agents optimize: "Does it compile and pass tests?"

SWE-RL enables: "Does it pass tests AND maintain performance/UX/accessibility?"

This matters for real-world deployment where a "correct" fix that tanks Core Web Vitals is unacceptable.

### 2. Production-Ready RL Infrastructure

The rollout system scales to 64+ parallel environments without blocking:

```
RolloutCoordinator
├── EnvMaster (singleton)           # Task queue, no barriers
├── TrainerActor (singleton)        # GRPO trajectory collection
├── InferenceRouter (per-node)      # Batched policy inference
└── EnvActor (N per node)           # Async environment execution
```

Key properties:
- **No step barriers** - Fast envs don't wait for slow ones
- **No episode barriers** - Continuous task dispatch
- **Per-env isolation** - One crash doesn't kill the cluster
- **GPU locality** - Inference routers colocated with envs

This is the kind of infrastructure usually only available inside Google/OpenAI.

### 3. Multimodal Observation Space

The reward collector integrates:
- Screenshots (vision)
- Accessibility trees (structure)
- Performance metrics (behavior)
- Code diffs (text)
- Test results (boolean)

Training on this heterogeneous signal teaches models to understand the relationship between **code changes → browser behavior → user experience**.

### 4. New Evaluation Methodology

Beyond training, SWE-RL provides a new way to **evaluate** code agents:

| Traditional Eval | SWE-RL Eval |
|------------------|-------------|
| Task success rate | Task success + performance delta |
| Binary pass/fail | Continuous quality scores |
| Single dimension | 5 reward types, 20+ signals |

This enables nuanced comparisons: "Agent A passes 40% of tasks, Agent B passes 38%, but Agent B's fixes have 20% better Core Web Vitals."

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Host Machine                             │
│  └── docker compose -f docker-compose.ray.yml                   │
│      ├── ray-worker         # Agent + Gemini API               │
│      ├── ray-head           # Ray cluster coordination          │
│      ├── android-world      # Emulator + WootzApp + ChromiumRL  │
│      ├── nodemanager        # Container lifecycle               │
│      └── task-containers    # SWE-bench environments            │
└─────────────────────────────────────────────────────────────────┘
```

The agent loop:
1. Receive task (SWE-bench issue)
2. Generate patch via Gemini
3. Apply to task container
4. Load result in WootzApp browser
5. Capture screenshots, accessibility tree, ChromiumRL metrics
6. Compare to reference (gold patch)
7. Compute multi-signal reward
8. Feed to GRPO trainer

---

## Quick Start

```bash
# Prerequisites
cp /path/to/gcp-service-account.json secrets/
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/

# Build ENTIRE stack (MANDATORY before ANY execution)
# WARNING: Never build individual containers (e.g., `build ray-worker`)
# Always build the full stack to ensure consistency
docker compose -f docker-compose.ray.yml --profile standalone build

# Run evaluation via the run script (RECOMMENDED)
./scripts/run_all_tasks.sh --limit 1

# Or run directly via docker compose
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    swe-rl execute --task design2code_0003
```

**CRITICAL:** Always rebuild the ENTIRE stack before running. Never build individual containers. See `CLAUDE.md` for development rules.

---

## Running Tests & Validation

### Unit Tests

```bash
# Build entire stack first (MANDATORY)
docker compose -f docker-compose.ray.yml --profile standalone build

# Run all rollout tests
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    pytest tests/rollout/ -v

# Run specific test files
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    pytest tests/rollout/test_schedulers.py tests/rollout/test_env_master.py -v

# Run SPEC-ROLLOUT regression tests (covers all fixed bugs)
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    pytest tests/rollout/test_spec_rollout_regressions.py -v
```

### CLI Validation

```bash
# Verify all CLI args are present
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    python -m swe_rl.rollout.coordinator_main --help

# Expected: Should show --scheduler-type, --horizon-policy, --early-stop-policy,
#           --max-steps, --max-episodes, --shds-easy-ratio, --shds-medium-ratio,
#           --shds-hard-ratio, --shds-seed, --bucket-horizons-*, --dom-patience
```

### Integration Validation

```bash
# Run a single Design2Code task (fastest validation)
./scripts/run_all_tasks.sh --limit 1

# Verify ChromiumRL signals are captured (look for CHROMIUMRL_TOTAL in output)
# Expected: layout_timing_reward, cls_attribution_reward, compositor_reward, etc.
```

### Verification Checklist

Before any PR or claiming a fix is complete:

1. **Rebuild entire stack**: `docker compose -f docker-compose.ray.yml --profile standalone build`
2. **Run unit tests**: `pytest tests/rollout/ -v` (expect 90+ tests passing)
3. **Run regression tests**: `pytest tests/rollout/test_spec_rollout_regressions.py -v` (32 tests)
4. **Run integration test**: `./scripts/run_all_tasks.sh --limit 1`

### Output Files

Evaluation results are saved to `output/`:

```
output/
├── summary.json                    # Aggregate stats for entire run
├── instances/
│   └── {task_id}/
│       ├── result.json             # Per-instance summary
│       └── attempt_1/
│           └── rewards.json        # Detailed reward breakdown
```

Example `summary.json` shows reward generation health:
```json
{
  "reward_health": {
    "visual": {"generated": 3, "total": 3, "rate": 1.0},
    "semantic": {"generated": 3, "total": 3, "rate": 1.0},
    "chromiumrl": {"generated": 3, "total": 3, "rate": 1.0},
    "patch_similarity": {"generated": 3, "total": 3, "rate": 1.0},
    "test": {"generated": 3, "total": 3, "rate": 1.0}
  },
  "average_rewards": {
    "visual": 0.959,
    "semantic": 0.815,
    "chromiumrl": 0.229,
    "combined": 0.252
  }
}
```

---

## Current Status

| Component | Status |
|-----------|--------|
| ChromiumRL integration | Production |
| Multi-signal rewards (5 types) | Production |
| Browser automation (WootzApp) | Production |
| Async rollout system | Validated |
| SWE-bench task execution | Production |
| Canary tasks (click/scroll/type) | Production |
| Design2Code tasks | Production |
| GRPO training loop | Infrastructure ready |

### Available Task Types

| Type | Description | Example |
|------|-------------|---------|
| **SWE-bench** | Real GitHub issues from popular repos | `django__django-10914` |
| **Canary** | Simple UI interaction tests | `canary_click`, `canary_scroll`, `canary_type` |
| **Design2Code** | HTML/CSS generation from reference images | `design2code_0000` |

All task types generate the same 5 reward signals, enabling unified training across code fixes, UI interactions, and frontend generation.

---

## CLI Reference

```bash
# Evaluate tasks with Best-of-K sampling
swe-rl evaluate --task <task_id> --best-of-k 3 --model gemini-2.0-flash

# Run all available local tasks
swe-rl evaluate --run-all --limit 10

# List available tasks
swe-rl evaluate --list-tasks

# Validate task configurations
swe-rl evaluate --validate-tasks

# Check environment setup
swe-rl evaluate --check-env
```

---

## Project Structure

```
swe_rl/
├── rewards/
│   ├── chromiumrl.py          # 9-dimensional browser metrics
│   ├── visual.py              # SSIM screenshot comparison
│   ├── semantic_reward.py     # Accessibility tree analysis
│   ├── patch_similarity.py    # Code diff scoring
│   └── composite.py           # Weighted combination
├── rollout/
│   ├── coordinator.py         # Distributed orchestration
│   ├── env_actor.py           # Async environment FSM
│   ├── env_master.py          # Task queue management
│   ├── trainer_actor.py       # GRPO trajectory collection
│   ├── horizon.py             # Horizon policies (fixed, bucketed)
│   ├── early_stop.py          # Early stop policies (default, dom_progress)
│   └── schedulers/
│       ├── base.py            # TaskScheduler protocol, TaskStats
│       ├── fifo.py            # FifoScheduler (default)
│       └── shds.py            # ShdsScheduler (difficulty-based)
├── openhands/
│   ├── agent.py               # Gemini-based agent
│   ├── evaluator.py           # Best-of-K orchestration
│   └── reward_collector.py    # Multi-signal collection
└── nodemanager/               # Container lifecycle daemon
```

---

## Scheduler Abstractions (SPEC-ROLLOUT)

The rollout system uses pluggable schedulers for task selection, horizon enforcement, and early stopping.

### Task Schedulers

| Scheduler | Description | Use Case |
|-----------|-------------|----------|
| **FifoScheduler** | Simple FIFO queue (default) | Deterministic task ordering |
| **ShdsScheduler** | Short-Horizon Diversified Scheduler | Maximizes trajectories/hour with task diversity |

**SHDS** samples tasks from difficulty buckets based on online success rate:
- **Easy** (success_rate ≥ 0.6): 70% of samples, 8-step horizon
- **Medium** (0.2 ≤ rate < 0.6): 20% of samples, 16-step horizon
- **Hard** (rate < 0.2): 10% of samples, 32-step horizon

```bash
# Use SHDS scheduler with bucketed horizons
swe-rl evaluate --scheduler-type shds --horizon-policy bucketed
```

### Horizon Policies

| Policy | Description |
|--------|-------------|
| **FixedHorizonPolicy** | Constant max_steps for all tasks (default: 16) |
| **BucketedHorizonPolicy** | Per-difficulty max_steps (easy=8, medium=16, hard=32) |

```bash
# Fixed 32-step horizon
swe-rl evaluate --horizon-policy fixed --max-steps 32

# Bucketed horizon based on task difficulty
swe-rl evaluate --horizon-policy bucketed \
    --bucket-horizons-easy 8 \
    --bucket-horizons-medium 16 \
    --bucket-horizons-hard 32
```

### Early Stop Policies

| Policy | Description |
|--------|-------------|
| **DefaultStopPolicy** | Stops on task_failed, max_steps_exceeded |
| **DomProgressStopPolicy** | Also stops if DOM unchanged for N steps (patience=3) |

```bash
# DOM progress early stopping (detects stuck agents)
swe-rl evaluate --early-stop-policy dom_progress --dom-patience 3
```

### Configuration Reference

```python
# All scheduler-related config options
RolloutConfig(
    scheduler_type="fifo",        # fifo | shds
    horizon_policy="fixed",       # fixed | bucketed
    early_stop_policy="default",  # default | dom_progress
    max_steps=16,                 # Default horizon
    bucket_horizons_easy=8,       # Easy task horizon
    bucket_horizons_medium=16,    # Medium task horizon
    bucket_horizons_hard=32,      # Hard task horizon
    shds_easy_ratio=0.7,          # SHDS easy bucket sample ratio
    shds_medium_ratio=0.2,        # SHDS medium bucket sample ratio
    shds_hard_ratio=0.1,          # SHDS hard bucket sample ratio
    shds_seed=0,                  # SHDS random seed
    dom_patience=3,               # DOM stale detection patience
)
```

---

## The Opportunity

RL transformed game-playing (AlphaGo), robotics (RT-2), and language models (ChatGPT via RLHF). Code agents are next, but they need dense rewards.

**SWE-RL provides the missing infrastructure:** browser-based observation that turns sparse test signals into rich, continuous, multi-dimensional rewards.

The company that trains code agents with dense behavioral rewards will build agents that don't just pass tests—they write code humans actually want to deploy.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Learnings & Fixes (January 2026 - Gemini/SkyRL Integration)

This section documents recent debugging efforts and fixes applied to the Gemini/OpenHands integration within SkyRL.

### 1. Dependency Conflict: `litellm` vs `aiohttp` (SOLVED)

**Issue:** The `openhands` agent failed to start due to an `ImportError` or runtime crash related to `aiohttp`.
**Cause:** `litellm` (used by OpenHands) had a strict dependency on an older version of `aiohttp`, while other parts of the system pulled in a newer version (3.10+), causing incompatibility.
**Fix:** Explicitly pinned `aiohttp<3.10` in the environment configuration or updated `litellm` to a compatible version. The agent now initializes the LLM client successfully.

### 2. Timeout & Initialization Issues (SOLVED)

**Issue:** The agent process often timed out or hung during the initial setup phase.
**Cause:** Slow initialization of the Jupyter plugin and heavy container startup operations exceeded the default timeouts.
**Fix:** Adjusted timeout thresholds and streamlined the startup sequence. The "Timeout" error during agent boot is no longer a blocker.

### 3. Persistent Network/Logic Issue (ONGOING)

**Issue:** While the `design2code` tasks run and evaluate correctly, the `django__django-10914` task consistently fails to produce a valid solution (Resolve Rate: 0%).
**Symptoms:**
- **Socket Error:** `Servname not supported for ai_socktype` errors occur when the OpenHands agent attempts to initialize its internal networking (specifically related to the Jupyter requirement).
- **Pydantic Validation Error:** Attempting to programmatically disable plugins via `OpenHandsConfig(disable_plugins=['jupyter'])` failed because the installed version of the framework uses a strict Pydantic schema that does not yet support this key.
- **Logic Gap:** Even when the agent runs without crashing, it fails to generate a patch that passes the `FAIL_TO_PASS` tests, suggesting a mismatch between the agent's tool-use capability and the complexity of the Django codebase.

### 4. Architectural Learnings

- **Browser-Specific Verification:** We learned that simply checking if a CDP port (9224) is open is insufficient. Pre-flight checks must verify the **Browser Name/Version** (e.g., WootzApp/Chrome 127) to guarantee that ChromiumRL instrumentation is active. Generic Chrome instances will pass the port check but fail to provide performance rewards.
- **Sandbox Isolation:** Sibling container patterns require careful host-path mapping (via `HOST_PROJECT_DIR`) to ensure that spawned task containers can access the same workspace as the orchestrator.

### 5. Canary/Design2Code Tasks: Wrong Workdir (SOLVED - January 2026)

**Issue:** Canary tasks (`canary_click`, `canary_scroll`, `canary_type`) and Design2Code tasks failed with "URL not ready after 60.0s" errors. Visual, Semantic, and ChromiumRL rewards were all missing (0% generation rate).

**Cause:** The `_start_dev_server()` function in `reward_collector.py` hardcoded workdir logic:
```python
workdir = "/testproject" if repo == "django/django" else "/testbed"
```
But canary/design2code tasks use local Dockerfiles with `WORKDIR /app`, not `/testbed`. The server command `cd /testbed && python -m http.server 8000` failed silently because `/testbed` doesn't exist in these containers.

**Fix:** Modified `_start_dev_server()` to detect local tasks and use `/app`:
```python
from swe_rl.tasks.docker_builder import get_tasks_dir
tasks_dir = get_tasks_dir()
is_local_task = (tasks_dir / instance_id / "Dockerfile").exists()

if is_local_task:
    workdir = "/app"
elif repo == "django/django":
    workdir = "/testproject"
else:
    workdir = "/testbed"
```

**Result:** All canary tasks now achieve 100% reward generation.

### 6. Merge Conflict: Dangling References After TaskExecutor Refactor (SOLVED - January 2026)

**Issue:** After merging origin/skyrl's TaskExecutor refactor, `_get_swebench_image()` had broken code referencing undefined variables `dockerfile_path` and `task_dir`.

**Cause:** Partial merge left orphaned code from before the TaskExecutor abstraction was added.

**Fix:** Resolved by taking origin/skyrl's clean TaskExecutor implementation:
```python
from swe_rl.tasks.executor import TaskExecutor
executor = TaskExecutor(network=self.docker_network)
try:
    spec = executor.load_task(instance_id)
    if executor.image_exists(spec):
        return spec.image_name
    return executor.build_image(spec)
except Exception as e:
    logger.warning(f"Failed to load or build local task {instance_id}: {e}")
```

### 7. Runtime Connection Handling: async/sync Mismatch (SOLVED)

**Issue:** OpenHands runtime failed to initialize properly.

**Cause:** origin/skyrl removed the `runtime.connect()` call with a comment "ainit method does not exist", but the runtime DOES need explicit connection.

**Fix:** Kept HEAD's correct implementation:
```python
await asyncio.wait_for(runtime.connect(), timeout=120)
```

### 8. Patch Extraction: Wrong API Usage (SOLVED)

**Issue:** Agent patches weren't being extracted correctly.

**Cause:** origin/skyrl used dict-based actions `{"action": "run", "args": {...}}` instead of proper OpenHands API.

**Fix:** Kept HEAD's correct implementation using `CmdRunAction`:
```python
from openhands.events.action import CmdRunAction
stage_action = CmdRunAction(command="cd /workspace/repo && git add -A")
runtime.run_action(stage_action)
action = CmdRunAction(command="cd /workspace/repo && git diff --cached")
obs = runtime.run_action(action)
```

### 9. Gold Patch Null Check (SOLVED)

**Issue:** `_create_gold_container()` could crash on tasks without a gold patch.

**Fix:** Added null check from origin/skyrl:
```python
if gold_patch and gold_patch.strip():  # Was: if gold_patch.strip():
```

### 10. Add Verification Tests Before Claiming "Fixed" (LESSON LEARNED)

**Issue:** Code cleanup and fixes were claimed complete without automated verification, leading to broken code being merged.

**Example:** The NodeManager cleanup removed `node_manager.py` and `node_manager_core.py`, but without tests to verify:
- No stale imports remained
- Config fields were actually removed
- The coordinator still worked without NodeManager

**Fix:** Created `tests/rollout/test_cleanup_verification.py` with 18 pytest tests that verify:
```python
def test_node_manager_files_deleted():
    """Verify deprecated node_manager files are gone."""
    assert not (Path("swe_rl/rollout/node_manager.py")).exists()
    assert not (Path("swe_rl/rollout/node_manager_core.py")).exists()

def test_no_stale_imports():
    """Verify no code imports deleted modules."""
    # grep for 'from swe_rl.rollout.node_manager' should return nothing

def test_coordinator_imports_cleanly():
    """Verify coordinator works without NodeManager."""
    from swe_rl.rollout.coordinator import RolloutCoordinator  # Should not raise
```

**Rule:** Every cleanup or fix should have a corresponding test that can be run to verify the claim.

### 11. Question Merges: Verify Issues Exist Before Merging (LESSON LEARNED)

**Issue:** Merged origin/skyrl without verifying the "fixes" were solving actual problems.

**What happened:**
- origin/skyrl claimed to fix "aiohttp compatibility" and "initialization issues"
- Tests were already passing before the merge
- Merged anyway without asking "what specific failure does this fix?"
- The merge introduced NEW problems (dangling variable references) that had to be fixed

**What should have been done:**
1. Ask: "What specific test/command fails without this change?"
2. Reproduce the failure first
3. If you can't reproduce it, the "fix" may not be needed
4. The real bug (canary workdir) was found independently, NOT from the merge

**Rule:** Don't merge "fixes" that don't have a reproducible failure. Code changes should be driven by failing tests, not assumptions.

### 12. CRITICAL: Always Rebuild Before Running (RECURRING MISTAKE)

**Issue:** Tests were run without rebuilding containers after code changes, leading to misleading results where old code was still executing.

**Cause:** Docker containers copy source code at build time via `pip install -e .`. Host code changes are NOT automatically reflected in running containers.

**Symptoms:**
- Code fix appears correct but tests still fail
- "Fixed" bug still reproduces
- Confusion about whether changes had any effect

**Fix:** ALWAYS run the full stack build before any test:
```bash
# MANDATORY before ANY execution after code changes:
docker compose -f docker-compose.ray.yml --profile standalone build

# Then run tests:
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    swe-rl evaluate --task <task_id>
```

**Why this matters:** Running tests on stale containers wastes time and creates false impressions. This mistake was made multiple times during development - the fix would be implemented correctly but tests would fail because the old code was still running.

### 13. LocalMasterHandle Wrong Pattern: Methods vs Attributes (SPEC-ROLLOUT - January 2026)

**Issue:** Local mode (non-Ray execution) raised `AttributeError` on the first master call.

**Cause:** `LocalMasterHandle` was implemented with methods that return a `MockRemote` object:
```python
# WRONG - returns a callable, not an attribute with .remote()
class LocalMasterHandle:
    def worker_ready(self, *args, **kwargs):
        return MockRemote(self._master.worker_ready, *args, **kwargs)
```

But Ray actor handles work differently - you call `handle.method.remote(...)` where `method` is an **attribute** that has a `.remote()` method, not a function that returns one:
```python
# EnvActor does this:
self._master_handle.worker_ready.remote(self.env_id)  # AttributeError!
```

**Fix:** Create attributes with `.remote()` methods:
```python
# CORRECT - attribute with .remote() method
class MockMethod:
    def __init__(self, target_func):
        self._target_func = target_func

    def remote(self, *args, **kwargs):
        return self._target_func(*args, **kwargs)

class LocalMasterHandle:
    def __init__(self, master):
        self.worker_ready = MockMethod(master.worker_ready)  # Attribute, not method
        self.report_error = MockMethod(master.worker_error)
```

**Lesson:** When mimicking Ray actor handles, understand the actual API pattern (`handle.method.remote()`) rather than guessing.

### 14. Building Individual Containers Instead of Full Stack (RECURRING MISTAKE)

**Issue:** After code changes, ran `docker compose build ray-worker` instead of the full stack, causing stale code to be tested.

**What happened:**
```bash
# WRONG - builds only ray-worker, other containers may have stale dependencies
docker compose -f docker-compose.ray.yml --profile standalone build ray-worker

# Tests fail with confusing errors because other containers weren't rebuilt
```

**Fix:** ALWAYS build the entire stack:
```bash
# CORRECT - rebuilds all containers in the profile
docker compose -f docker-compose.ray.yml --profile standalone build
```

**Why this matters:** Profile-based builds ensure all inter-container dependencies are consistent. Building individual containers can leave the system in an inconsistent state where containers have mismatched code versions.

### 15. CLI Args Defined But Not Wired to Config (SPEC-ROLLOUT)

**Issue:** Scheduler CLI arguments (`--scheduler-type`, `--horizon-policy`, etc.) were added to argparse but never passed to `RolloutConfig` construction.

**Cause:** Added the argparse definitions but forgot to update the config construction:
```python
# Args were defined:
parser.add_argument("--scheduler-type", ...)
parser.add_argument("--horizon-policy", ...)

# But config construction was unchanged:
config = RolloutConfig(
    ray_address=args.ray_address,
    # Missing: scheduler_type=args.scheduler_type, etc.
)
```

**Fix:** Always verify both sides of the wiring:
```python
config = RolloutConfig(
    ...
    scheduler_type=args.scheduler_type,
    horizon_policy=args.horizon_policy,
    early_stop_policy=args.early_stop_policy,
    max_steps=args.max_steps,
    max_episodes=args.max_episodes,
)
```

**Lesson:** When adding CLI args, grep for the config construction site and update it in the same commit.

### 16. Missing CLI Arg for Config Field (--shds-seed)

**Issue:** `RolloutConfig.shds_seed` existed but had no CLI argument, making reproducible SHDS sampling impossible from the command line.

**Cause:** Config field was added during scheduler implementation, but CLI arg was forgotten.

**Fix:** Added `--shds-seed` argument and wired it to config:
```python
parser.add_argument(
    "--shds-seed",
    type=int,
    default=None,
    help="SHDS: random seed for reproducible sampling (None = non-deterministic)",
)
# And in config construction:
shds_seed=args.shds_seed,
```

**Lesson:** When adding config fields, immediately add corresponding CLI args. Use a checklist.

### 17. Test Regex Patterns Not Matching Actual Errors

**Issue:** Regression tests passed locally but failed to catch actual bugs because regex patterns didn't match real error messages.

**Example:**
```python
# Test expected:
with pytest.raises(ValueError, match="sum to 1.0"):

# Actual error was:
ValueError: SHDS ratios must sum to ~1.0, got 1.5

# "sum to 1.0" doesn't match "sum to ~1.0"
```

**Fix:** Use more flexible patterns:
```python
with pytest.raises(ValueError, match="SHDS ratios must sum"):
```

**Lesson:** When writing exception tests, copy the actual error message format from the code, or use anchored patterns that can't accidentally pass.

### Summary
- **Design2Code:** Fully functional.
- **Canary Tasks:** Fully functional (after workdir fix).
- **SWE-bench (Django):** Infrastructure works, but agent success rate is 0% due to internal agent logic/networking hurdles.
