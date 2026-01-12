# SWE-RL: Reinforcement Learning for Code with Rich Reward Signals

## The Problem

Training AI agents to fix real software bugs is hard. The traditional approach—running tests and checking pass/fail—gives you a **sparse, binary reward signal**. Most agent attempts fail completely, providing no gradient toward better solutions. An agent that's 90% correct gets the same reward (zero) as one that's completely wrong.

This makes RL training inefficient:
- **Sparse rewards** → slow learning, high variance
- **No partial credit** → can't learn from "almost right" attempts
- **Binary feedback** → no signal for incremental improvement

## Our Approach: Multi-Signal Rewards from Browser Observation

Instead of just running tests, we **observe the agent's work through a real browser** and extract multiple reward signals:

| Signal | What It Captures | Why It Helps |
|--------|------------------|--------------|
| **Visual (SSIM)** | Does the output LOOK right? | Catches rendering issues test might miss |
| **Semantic** | Does the accessibility tree match? | Structural correctness independent of styling |
| **ChromiumRL** | Is the page responsive? Fast? | Performance matters for user experience |
| **Patch Similarity** | How close to the gold solution? | Smooth gradient toward correct answer |
| **Test Outcome** | Did tests pass? | Ground truth, but sparse |

The hypothesis: **Richer reward signals provide smoother gradients for RL training.** A patch that renders correctly but fails one test gets partial credit, not zero. This should enable faster, more stable training.

## How It Works

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           SWE-RL Architecture                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────┐    ┌──────────────────┐    ┌─────────────────────────┐   │
│   │   Agent     │───▶│  Task Container  │───▶│   Android Emulator      │   │
│   │  (Gemini)   │    │  (SWE-bench)     │    │   + WootzApp Browser    │   │
│   └─────────────┘    └──────────────────┘    │   + ChromiumRL          │   │
│         │                    │               └───────────┬─────────────┘   │
│         │                    │                           │                 │
│         │              ┌─────▼─────┐              ┌──────▼──────┐         │
│         │              │   Patch   │              │ Screenshot  │         │
│         │              │  Output   │              │ + Metrics   │         │
│         │              └─────┬─────┘              └──────┬──────┘         │
│         │                    │                           │                 │
│         │              ┌─────▼───────────────────────────▼─────┐          │
│         │              │         Reward Collector              │          │
│         │              │  ┌────────┐ ┌──────────┐ ┌─────────┐  │          │
│         │              │  │ Visual │ │ Semantic │ │ChromiumRL│ │          │
│         │              │  │ (SSIM) │ │  (A11y)  │ │  (Perf) │  │          │
│         │              │  └────────┘ └──────────┘ └─────────┘  │          │
│         │              │  ┌────────────┐ ┌──────────────────┐  │          │
│         │              │  │   Patch    │ │   Test Outcome   │  │          │
│         │              │  │ Similarity │ │   (Pass/Fail)    │  │          │
│         │              │  └────────────┘ └──────────────────┘  │          │
│         │              └───────────────────┬───────────────────┘          │
│         │                                  │                               │
│         │                          ┌───────▼───────┐                      │
│         └──────────────────────────│ Combined      │                      │
│                                    │ Reward: 0.68  │                      │
│                                    └───────────────┘                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

The agent generates a patch. We:
1. Apply it to a task container (real codebase checkout)
2. Serve the result through a web server
3. Load it in a real browser (WootzApp with ChromiumRL instrumentation)
4. Capture screenshots, accessibility trees, performance metrics
5. Compare against reference (gold patch output)
6. Compute multi-signal reward

## The Rollout System: Scaling to Many Environments

For RL training, you need to collect thousands of trajectories. Running one environment at a time is too slow. We built an **async rollout system** that runs 64+ environments in parallel without blocking.

### The Challenge

Naive parallelism fails because:
- Some environments are slow (complex tasks, network issues)
- Waiting for the slowest env kills throughput
- Global synchronization creates bottlenecks
- Browser crashes and CDP disconnects are common

### Our Solution: WebGym-Style Async Rollout

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Async Rollout Architecture                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌───────────────────────────────────────────────────────────────────┐    │
│   │                      RolloutCoordinator                           │    │
│   │  - No blocking ray.get() calls                                    │    │
│   │  - Fire-and-forget action dispatch                                │    │
│   │  - Queue-based communication                                      │    │
│   └───────────────────────────────────────────────────────────────────┘    │
│                                    │                                        │
│            ┌───────────────────────┼───────────────────────┐               │
│            │                       │                       │                │
│   ┌────────▼────────┐    ┌────────▼────────┐    ┌────────▼────────┐       │
│   │   EnvActor 0    │    │   EnvActor 1    │    │   EnvActor N    │       │
│   │  (8-state FSM)  │    │  (8-state FSM)  │    │  (8-state FSM)  │       │
│   │                 │    │                 │    │                 │       │
│   │  Each env waits │    │  Each env waits │    │  Each env waits │       │
│   │  only on its    │    │  only on its    │    │  only on its    │       │
│   │  own action     │    │  own action     │    │  own action     │       │
│   └─────────────────┘    └─────────────────┘    └─────────────────┘       │
│            │                       │                       │                │
│            └───────────────────────┼───────────────────────┘               │
│                                    │                                        │
│                     ┌──────────────▼──────────────┐                        │
│                     │      InferenceRouter        │                        │
│                     │                             │                        │
│                     │  ┌─────────────────────┐   │                        │
│                     │  │   FairScheduler     │   │                        │
│                     │  │  Per-env queues     │   │                        │
│                     │  │  Round-robin batch  │   │                        │
│                     │  └─────────────────────┘   │                        │
│                     │                             │                        │
│                     │  ┌─────────────────────┐   │                        │
│                     │  │   BatchCollector    │   │                        │
│                     │  │  max_wait_ms=200    │   │                        │
│                     │  │  No straggler wait  │   │                        │
│                     │  └─────────────────────┘   │                        │
│                     └─────────────────────────────┘                        │
│                                    │                                        │
│                     ┌──────────────▼──────────────┐                        │
│                     │      PolicyBackend          │                        │
│                     │   (Gemini via Vertex AI)    │                        │
│                     └─────────────────────────────┘                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Key principles:**

| Principle | Implementation | Why It Matters |
|-----------|----------------|----------------|
| **No step barriers** | Each env waits on its own `action_queue` | Fast envs don't wait for slow ones |
| **No episode barriers** | EnvMaster dispatches immediately | No global sync points |
| **No batch barriers** | `max_wait_ms=200` timeout | Partial batches go through |
| **Per-env isolation** | FairScheduler with separate queues | Full queue on env 0 doesn't block env 1 |
| **AT-MOST-ONCE delivery** | Triple validation (epoch, step_id, duplicate) | No action replay bugs |
| **Graceful degradation** | CDP disconnect threshold → DEGRADED state | System continues with remaining envs |

### Validation Framework

We validate the rollout system **without running full RL training**:

| Test | What It Proves | Status |
|------|----------------|--------|
| **Trajectory Integrity** | Data is correct (no corruption, proper ordering) | 21/21 tests pass |
| **Fault Injection** | System recovers from failures (CDP disconnect, timeouts) | 17/17 tests pass |
| **Async Proof** | No hidden barriers (throughput ~2x drop with stragglers, not collapse) | 14/14 tests pass |
| **Canary Tasks** | Browser interaction works (click, type, scroll) | 3/3 tasks pass |
| **Throughput Benchmark** | Sustained load without degradation | Script ready |

## Project Structure

```
swe_rl/
├── rollout/                    # Async rollout system
│   ├── coordinator.py          # Wires all components
│   ├── env_actor.py            # 8-state environment FSM
│   ├── env_master.py           # Task allocation (no barriers)
│   ├── inference_router.py     # Per-node batching
│   ├── flow_control.py         # FairScheduler, BatchCollector
│   ├── policy_backend.py       # Gemini/LocalVLM backends
│   ├── messages.py             # ObsReady, ActionReady, etc.
│   ├── config.py               # RolloutConfig
│   ├── env_reset.py            # Userspace reboot, CDP reconnect
│   ├── screenshot.py           # WebP optimization
│   └── trainer_actor.py        # GRPO trajectory grouping
│
├── rewards/                    # Multi-signal reward computation
│   ├── visual.py               # SSIM screenshot comparison
│   ├── semantic_reward.py      # Accessibility tree comparison
│   ├── chromiumrl.py           # Browser performance metrics
│   ├── patch_similarity.py     # Code diff similarity
│   ├── ground_truth.py         # CLIP, Design2Code metrics
│   └── composite.py            # Weighted combination
│
├── browser/                    # Browser automation
│   ├── cdp_client.py           # Chrome DevTools Protocol client
│   └── web_vitals.py           # Core Web Vitals extraction
│
├── tasks/                      # Task management
│   ├── builders/
│   │   ├── swebench.py         # SWE-bench task builder
│   │   └── design2code.py      # Design2Code task builder
│   ├── executor.py             # Task execution
│   └── docker_builder.py       # Task container creation
│
├── openhands/                  # Agent integration
│   ├── agent.py                # Gemini-based agent
│   ├── evaluator.py            # Best-of-K orchestrator
│   └── reward_collector.py     # Multi-signal collection
│
└── skyrl/                      # SkyRL training integration
    ├── env/                    # OpenRL environment wrappers
    ├── reward/                 # Multi-signal reward adapters
    └── generator/              # Trajectory generation
```

## Quick Start

```bash
# Prerequisites
cp /path/to/gcp-service-account.json secrets/
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/

# Build the system
docker compose -f docker-compose.ray.yml --profile standalone build

# Run canary validation (verify browser works)
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    python scripts/validate_canary.py

# Run a single SWE-bench task
./scripts/run_all_tasks.sh --task django__django-10914

# Run validation tests
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    pytest tests/rollout/ -v -m "not integration"
```

## Current Status

| Component | Status | Notes |
|-----------|--------|-------|
| Multi-signal rewards | Production | 5 signals collecting |
| Browser automation | Production | WootzApp + ChromiumRL |
| Task execution | Production | SWE-bench, Design2Code |
| Rollout system | Validated | 49/49 unit tests pass |
| GRPO training | Pending | Infrastructure ready |

## Why This Matters

This project is infrastructure for a research question: **Can richer reward signals improve RL training for coding agents?**

Current approaches (SWE-agent, Devin, etc.) use LLMs with prompting or fine-tuning. RL training is rare because:
1. Reward signals are sparse (test pass/fail)
2. Episodes are long (many steps to fix a bug)
3. Action space is huge (arbitrary code edits)

We're betting that multi-signal rewards from browser observation can overcome (1)—providing dense feedback that enables efficient RL training even with challenges (2) and (3).

If this works, it opens a path to training coding agents that improve through experience, not just through larger pretraining or better prompts.

## Architecture Decisions

| Decision | Rationale |
|----------|-----------|
| **Pure Docker** | Reproducibility, isolation, CI/CD ready |
| **Emulator restart between tasks** | Clean state > optimization; debugging state issues costs more than restart |
| **Gemini only** | Cost, consistency, single integration point |
| **WebGym-style async** | Proven pattern for high-throughput browser RL |
| **Per-env queues** | Isolation prevents cascade failures |
| **AT-MOST-ONCE delivery** | Correctness over throughput; replay bugs are silent corruption |

## Running Tests

```bash
# Unit tests (no emulator needed)
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    pytest tests/rollout/ -v -m "not integration"

# Validation tests
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    pytest tests/rollout/test_trajectory_integrity.py \
           tests/rollout/test_fault_injection.py \
           tests/rollout/test_async_proof.py -v

# Canary validation
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    python scripts/validate_canary.py

# Throughput benchmark (30 min)
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    python scripts/validate_throughput.py --duration 1800
```

## Future Work

1. **GRPO training loop** - Use collected trajectories for policy improvement
2. **Multi-node deployment** - Scale to 64+ environments across Ray cluster
3. **Baseline comparisons** - Compare multi-signal vs test-only reward training
4. **Curriculum learning** - Start with easy tasks, increase difficulty
5. **Reward shaping experiments** - Ablate each signal's contribution

## License

MIT License. See [LICENSE](LICENSE) for details.
