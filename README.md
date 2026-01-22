# W8-RL: Dense Reward Signals for Training Code Agents

## The Problem

Current code agents rely on **sparse, binary rewards**:

```
Agent generates patch → Run tests → Pass (1.0) or Fail (0.0)
```

A patch that's 90% correct gets the same reward (zero) as one that's completely wrong. RL needs dense signals to learn efficiently.

## Our Solution

We instrument a real browser (WootzApp with **ChromiumRL**) to extract **continuous reward signals** at every step:

| Signal | Dimensions | What It Measures |
|--------|------------|------------------|
| **ChromiumRL** | 9 | Layout timing, CLS, paint time, GPU memory, LCP |
| **Visual** | 1 | SSIM screenshot similarity to reference |
| **Semantic** | 6 | Accessibility tree structure comparison |
| **Patch** | 1 | Diff distance to gold solution |
| **Test** | 1 | Pass/fail (ground truth) |

```python
# Dense reward computation
reward = (
    0.10 * visual_similarity +      # Does it look right?
    0.15 * semantic_score +         # Is it accessible?
    0.15 * chromiumrl_score +       # Is it performant?
    0.20 * patch_similarity +       # How close to gold?
    0.40 * test_outcome             # Do tests pass?
)
```

---

## Quick Start

```bash
# Prerequisites
cp /path/to/gcp-service-account.json secrets/
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/

# Build ENTIRE stack (MANDATORY before any execution)
docker compose -f docker-compose.ray.yml --profile standalone build

# Run a task
./scripts/run_all_tasks.sh --task django__django-10914
```

### Task Types

| Type | Description | Example |
|------|-------------|---------|
| **SWE-bench** | GitHub issues from popular repos | `django__django-10914` |
| **Canary** | Simple UI interaction tests | `canary_click`, `canary_scroll` |
| **Design2Code** | HTML/CSS from reference images | `design2code_0000` |

---

## Multi-Framework Support

W8-RL supports multiple RL framework interfaces:

### OpenEnv Interface (HTTP/WebSocket)

```bash
./scripts/run_design2code_openenv.sh design2code_0000 --use-reference-html
```

Prints a full reward breakdown (CLIP/SSIM/text + ChromiumRL signals) in JSON.

Uses FastAPI server with `W8RLEnvClient`:
- `POST /reset` - Initialize episode
- `POST /step` - Execute action (also available via WebSocket)
- `GET /state` - Get episode state
- `POST /close` - Cleanup

### SkyRL Interface (BaseTextEnv)

```bash
./scripts/run_design2code_skyrl.sh design2code_0000 --use-reference-html
```

Prints the same reward breakdown as the OpenEnv interface.

Uses `Design2CodeSkyRLEnv` with OpenAI-style messages:
- `init(ConversationType)` - Initialize with prompt
- `step(str)` - Execute text action
- `close()` - Cleanup

Both interfaces produce **identical rewards** for the same task.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  docker compose -f docker-compose.ray.yml --profile standalone  │
│  ├── ray-head           # Cluster coordination + dashboard      │
│  ├── ray-worker         # Agent + Gemini API                    │
│  ├── android-world      # Emulator + WootzApp + ChromiumRL      │
│  └── task-containers    # SWE-bench environments (spawned)      │
└─────────────────────────────────────────────────────────────────┘
```

### IMPALA/SEED-RL Style Rollout System

```
RolloutCoordinator
├── PolicyBackendActor     # Centralized LLM inference (Gemini)
├── EnvMaster              # Task queue management
├── InferenceRouter        # Per-node batched inference
└── EnvActor (N per node)  # Async environment execution
```

- **No step barriers** - Fast envs don't wait for slow ones
- **No episode barriers** - Continuous task dispatch
- **Per-env isolation** - One crash doesn't kill the cluster

---

## Script Options

```bash
# Single task
./scripts/run_all_tasks.sh --task django__django-10914

# Multiple tasks
./scripts/run_all_tasks.sh --limit 5

# Different model
./scripts/run_all_tasks.sh --task design2code_0003 --model gemini-2.5-pro

# SHDS scheduler (difficulty-based sampling)
./scripts/run_all_tasks.sh --scheduler-type shds --horizon-policy bucketed --max-episodes 100

# Skip visual rewards (faster)
./scripts/run_all_tasks.sh --task canary_click --skip-visual
```

### Scheduler Options

| Flag | Default | Description |
|------|---------|-------------|
| `--scheduler-type` | fifo | `fifo` or `shds` (difficulty-based) |
| `--horizon-policy` | fixed | `fixed` or `bucketed` (per-difficulty) |
| `--max-steps` | 16 | Default max steps per episode |
| `--max-episodes` | None | **Required for SHDS** |

---

## Running Tests

```bash
# Build first (MANDATORY)
docker compose -f docker-compose.ray.yml --profile standalone build

# Unit tests
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    pytest tests/rollout/ -v

# Lint tests
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
    -v "$PWD":/home/ray/app -w /home/ray/app ray-worker \
    pytest tests/lint -v

# Integration test
./scripts/run_all_tasks.sh --limit 1
```

---

## Project Structure

```
w8_rl/
├── rewards/
│   ├── chromiumrl.py          # 9-dimensional browser metrics
│   ├── visual.py              # SSIM screenshot comparison
│   ├── semantic_reward.py     # Accessibility tree analysis
│   └── composite.py           # Weighted combination
├── rollout/
│   ├── coordinator.py         # Distributed orchestration
│   ├── env_actor.py           # Async environment FSM
│   ├── policy_backend.py      # LLM inference (IMPALA-style)
│   └── schedulers/            # FIFO, SHDS schedulers
├── openenv/
│   ├── client.py              # W8RLEnvClient (HTTP)
│   ├── models.py              # W8RLAction, W8RLObservation
│   └── server/                # FastAPI server
├── skyrl/
│   └── env/
│       ├── design2code_env.py # Design2Code BaseTextEnv
│       └── swe_bench_env.py   # SWE-bench BaseTextEnv
└── openhands/
    ├── agent.py               # Gemini-based agent
    └── reward_collector.py    # Multi-signal collection
```

---

## Output Files

```
output/
├── summary.json                    # Aggregate stats
└── instances/{task_id}/
    ├── result.json                 # Per-instance summary
    └── attempt_1/rewards.json      # Detailed breakdown
```

Example `summary.json`:
```json
{
  "reward_health": {
    "visual": {"generated": 3, "total": 3, "rate": 1.0},
    "chromiumrl": {"generated": 3, "total": 3, "rate": 1.0}
  },
  "average_rewards": {
    "visual": 0.959,
    "chromiumrl": 0.229,
    "combined": 0.252
  }
}
```

---

## Critical Development Rules

1. **Everything runs in Docker** - Never run `python` or `w8-rl` on host
2. **Always rebuild full stack** - `docker compose build` after ANY code change
3. **Never build individual containers** - Always build entire profile
4. **Never `git push`** - User handles all pushes manually
5. **Gemini only** - No other LLM permitted

See `CLAUDE.md` for complete development guidelines.

---

## Ray Dashboard

Available at `http://localhost:8265` when using `run_all_tasks.sh`. All actors visible for monitoring:
- PolicyBackendActor (LLM inference)
- EnvMaster (task queue)
- InferenceRouter (batching)
- EnvActors (environments)

---

## Current Status

| Component | Status |
|-----------|--------|
| ChromiumRL integration | Production |
| Multi-signal rewards (5 types) | Production |
| OpenEnv interface | Production |
| SkyRL interface | Production |
| Async rollout system | Validated |
| Design2Code tasks | Production |
| SWE-bench tasks | Production |
| Canary tasks | Production |

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Appendix: Learnings & Fixes

For detailed debugging history and lessons learned during development (January 2026), see [LEARNINGS.md](LEARNINGS.md).

Key lessons:
- Always rebuild containers after code changes
- Ray auto-init can silently hang tests for 45 seconds
- Mock ALL Ray API entry points, not just initialization
- Don't merge "fixes" without reproducible failure cases
- Port conflicts from stale containers need pre-flight checks
