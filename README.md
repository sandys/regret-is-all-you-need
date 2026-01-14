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

# Build (MANDATORY before any execution)
docker compose -f docker-compose.ray.yml --profile standalone build

# Run evaluation on SWE-bench tasks
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    swe-rl evaluate --task django__django-10914 --best-of-k 1

# Run multiple tasks
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    swe-rl evaluate --limit 10 --best-of-k 3

# Run tests
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    pytest tests/rollout/ -v
```

**Important:** Always rebuild the full stack before running. See `CLAUDE.md` for development rules.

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
│   └── trainer_actor.py       # GRPO trajectory collection
├── openhands/
│   ├── agent.py               # Gemini-based agent
│   ├── evaluator.py           # Best-of-K orchestration
│   └── reward_collector.py    # Multi-signal collection
└── nodemanager/               # Container lifecycle daemon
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

### Summary
- **Design2Code:** Fully functional.
- **SWE-bench (Django):** Infrastructure works, but agent success rate is 0% due to internal agent logic/networking hurdles.

