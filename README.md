# W8-RL: Visual Reinforcement Learning for Code Agents

W8-RL is a framework for training code agents using **dense visual reward signals** from a real browser. Instead of binary pass/fail rewards, agents receive continuous feedback based on visual similarity, semantic structure, and performance metrics.

---

## Table of Contents

1. [What This Framework Does](#what-this-framework-does)
2. [Prerequisites](#prerequisites)
3. [Quick Start](#quick-start)
4. [Running Tasks](#running-tasks)
   - [Design2Code Tasks](#design2code-tasks)
   - [SWE-bench Tasks](#swe-bench-tasks)
   - [Canary Tasks](#canary-tasks)
5. [Observing Results](#observing-results)
6. [Understanding Rewards](#understanding-rewards)
7. [Testing](#testing)
8. [Architecture Overview](#architecture-overview)
9. [Troubleshooting](#troubleshooting)
10. [Development Guidelines](#development-guidelines)

---

## What This Framework Does

Traditional code agents get sparse rewards:
```
Agent writes code → Tests pass? → 1.0 (yes) or 0.0 (no)
```

A patch that's 90% correct gets the same zero reward as one that's completely wrong. This makes learning inefficient.

**W8-RL provides dense rewards** by running generated code in a real browser (WootzApp with ChromiumRL) and measuring:

| Signal | What It Measures |
|--------|------------------|
| **SSIM** | Pixel-level structural similarity |
| **CLIP** | Semantic similarity via vision model |
| **Block Match** | HTML structure alignment |
| **Text Match** | Text content accuracy |
| **Color Match** | Color palette similarity |
| **ChromiumRL** | Layout timing, CLS, paint time, GPU memory |

This means an agent that generates almost-correct HTML gets a reward of 0.8 instead of 0.0, enabling faster learning.

---

## Prerequisites

### Required Files

1. **GCP Service Account** (for Gemini API access):
   ```bash
   mkdir -p secrets
   cp /path/to/your-service-account.json secrets/gcp-service-account.json
   ```

2. **WootzApp APK** (the instrumented browser):
   ```bash
   cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
   ```

### System Requirements

- Docker with BuildKit enabled
- 16GB+ RAM (for Android emulator)
- x86_64 architecture (ARM not supported for emulator)

---

## Quick Start

### Step 1: Build the Docker Stack

**This is mandatory before running anything.** The entire system runs in Docker containers.

```bash
docker compose -f docker-compose.ray.yml --profile standalone build
```

This builds:
- `ray-head` - Cluster coordinator
- `ray-worker` - Task execution environment
- `android-world` - Android emulator with WootzApp browser

### Step 2: Run Your First Task

```bash
# Run a Design2Code task (generates HTML from an image)
./scripts/run_design2code_skyrl.sh design2code_0000 --episodes 1 --policy openhands
```

### Step 3: View Results

```bash
# Check the reward score
cat output/skyrl_results.jsonl | python3 -m json.tool
```

You should see output like:
```json
{
  "task_id": "design2code_0000",
  "total_reward": 0.6392,
  "metrics": {
    "final_signals": {
      "ground_truth": {
        "ssim": 0.8247,
        "clip": 0.8584,
        "block_match": 0.7318,
        "text_match": 0.0383,
        "color_match": 0.6269
      }
    }
  }
}
```

---

## Running Tasks

### Design2Code Tasks

Design2Code tasks challenge the agent to generate HTML/CSS that visually matches a reference image.

**Available tasks:**
| Task ID | Description |
|---------|-------------|
| `design2code_0000` | Webpage layout (160KB reference) |
| `design2code_0001` | Simple page (68KB reference) |
| `design2code_0002` | Complex layout (124KB reference) |

**Run a single task:**
```bash
./scripts/run_design2code_skyrl.sh design2code_0000 --episodes 1 --policy openhands
```

**Run with multiple episodes:**
```bash
./scripts/run_design2code_skyrl.sh design2code_0000 --episodes 5 --policy openhands
```

**Run with more steps per episode:**
```bash
./scripts/run_design2code_skyrl.sh design2code_0000 --episodes 1 --policy openhands --max-steps 16
```

**What happens:**
1. The system loads the reference image for the task
2. Gemini generates HTML/CSS code based on the image
3. The generated HTML is rendered in the WootzApp browser
4. Screenshots are taken and compared to the reference
5. Ground-truth metrics (SSIM, CLIP, etc.) are computed
6. Results are saved to `output/skyrl_results.jsonl`

### SWE-bench Tasks

SWE-bench tasks are real GitHub issues from popular repositories.

**Run a single SWE-bench task:**
```bash
./scripts/run_all_tasks.sh --task django__django-10914
```

**Run multiple tasks:**
```bash
./scripts/run_all_tasks.sh --limit 5
```

**What happens:**
1. The task container starts with the repository at the buggy commit
2. The agent receives the issue description
3. The agent generates a patch to fix the issue
4. Tests are run to verify the fix
5. Visual and semantic rewards are computed if applicable

### Canary Tasks

Canary tasks are simple UI interaction tests for validating the system.

```bash
./scripts/run_all_tasks.sh --task canary_click
./scripts/run_all_tasks.sh --task canary_scroll
```

---

## Observing Results

### Output Files

After running tasks, results are saved to the `output/` directory:

```
output/
├── skyrl_results.jsonl          # Episode summaries (one JSON per line)
├── skyrl_results.steps.jsonl    # Per-step rewards
├── skyrl_results.steps.csv      # CSV format for analysis
└── instances/{task_id}/         # Per-task detailed results
    ├── result.json
    └── attempt_1/rewards.json
```

### Reading Episode Results

```bash
# Pretty-print the episode summary
cat output/skyrl_results.jsonl | python3 -m json.tool

# Extract just the reward
cat output/skyrl_results.jsonl | python3 -c "import json,sys; print(json.load(sys.stdin)['total_reward'])"
```

### Reading Per-Step Rewards

The `.steps.jsonl` file shows how rewards changed during the episode:

```bash
cat output/skyrl_results.steps.jsonl
```

Example output:
```json
{"task_id": "design2code_0000", "episode": 0, "step": 1, "reward": 0.6392, "done": true}
```

### Ray Dashboard

The Ray dashboard provides real-time monitoring of the distributed system:

1. Start the stack (if not running):
   ```bash
   docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world
   ```

2. Open http://localhost:8265 in your browser

3. You'll see:
   - **Jobs** - Running evaluations
   - **Actors** - EnvActor, PolicyBackendActor, etc.
   - **Cluster** - Resource utilization
   - **Logs** - Real-time log streaming

### Checking Container Health

```bash
# Check if containers are running and healthy
docker compose -f docker-compose.ray.yml --profile standalone ps

# Check Android emulator health specifically
docker inspect android-world --format='{{.State.Health.Status}}'
# Should output: healthy

# Test CDP (Chrome DevTools Protocol) connection
curl -s -H 'Host: localhost' http://localhost:9224/json/version | python3 -m json.tool
```

### Viewing Logs

```bash
# All logs
docker compose -f docker-compose.ray.yml --profile standalone logs -f

# Just the Android emulator
docker compose -f docker-compose.ray.yml logs android-world

# Just the Ray head
docker compose -f docker-compose.ray.yml logs ray-head
```

---

## Understanding Rewards

### Ground Truth Metrics (Design2Code)

For Design2Code tasks, the reward is a weighted combination of:

| Metric | Weight | Description |
|--------|--------|-------------|
| **SSIM** | High | Structural Similarity Index - pixel structure |
| **CLIP** | High | Semantic similarity via CLIP embeddings |
| **Block Match** | Medium | How well HTML blocks align |
| **Text Match** | Medium | Text content accuracy |
| **Color Match** | Medium | Color palette similarity |

The `combined` score (0.0 to 1.0) is the weighted average used as the final reward.

### ChromiumRL Metrics

ChromiumRL extracts browser performance signals:

| Metric | Description |
|--------|-------------|
| Layout Time | Time spent computing layout |
| Paint Time | Time spent painting pixels |
| CLS | Cumulative Layout Shift (stability) |
| LCP | Largest Contentful Paint |
| GPU Memory | Graphics memory usage |

These are useful for training agents to generate performant code, not just visually correct code.

---

## Testing

### Run Lint Tests (Fast, No Docker Required)

Lint tests verify code structure and contracts:

```bash
python3 -m pytest tests/lint/ -v
```

### Run Unit Tests (In Docker)

```bash
# Build first
docker compose -f docker-compose.ray.yml --profile standalone build

# Run tests
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
    pytest tests/rollout/ -v
```

### Run Integration Test

The simplest integration test runs one task end-to-end:

```bash
./scripts/run_design2code_skyrl.sh design2code_0000 --episodes 1 --policy openhands
```

Check the exit code:
```bash
echo $?  # 0 = success
```

### Verify System Health

```bash
# 1. Build the stack
docker compose -f docker-compose.ray.yml --profile standalone build

# 2. Start services
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world

# 3. Wait for healthy status
for i in {1..60}; do
  status=$(docker inspect android-world --format='{{.State.Health.Status}}')
  echo "Android status: $status"
  [ "$status" = "healthy" ] && break
  sleep 5
done

# 4. Test CDP connection
curl -s -H 'Host: localhost' http://localhost:9224/json/version

# 5. Stop services
docker compose -f docker-compose.ray.yml --profile standalone down
```

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│  Host Machine                                                        │
│                                                                      │
│  ./scripts/run_design2code_skyrl.sh                                 │
│       │                                                              │
│       ▼                                                              │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Docker Network (ray-w8-rl)                                  │    │
│  │                                                              │    │
│  │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │    │
│  │  │  ray-head    │    │  ray-worker  │    │ android-world│   │    │
│  │  │              │◄──►│              │◄──►│              │   │    │
│  │  │  Dashboard   │    │  EnvActor    │    │  Emulator    │   │    │
│  │  │  :8265       │    │  Policy      │    │  WootzApp    │   │    │
│  │  │              │    │  Gemini      │    │  CDP :9224   │   │    │
│  │  └──────────────┘    └──────────────┘    └──────────────┘   │    │
│  │                              │                               │    │
│  │                              ▼                               │    │
│  │                      ┌──────────────┐                        │    │
│  │                      │task-container│  (spawned per task)    │    │
│  │                      │  :8000       │                        │    │
│  │                      └──────────────┘                        │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                      │
│  output/skyrl_results.jsonl  ◄── Results written here               │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Roles

| Component | Purpose |
|-----------|---------|
| **ray-head** | Cluster coordination, dashboard, task scheduling |
| **ray-worker** | Runs EnvActor, executes policies, manages episodes |
| **android-world** | Android emulator with WootzApp browser for rendering |
| **task-container** | Per-task environment (e.g., web server for Design2Code) |

### Data Flow

1. **Script starts** → Builds Docker, starts ray-head + android-world
2. **Episode begins** → Task container spawned, EnvActor created
3. **Policy runs** → Gemini generates HTML based on reference image
4. **Action submitted** → HTML rendered in WootzApp browser
5. **Reward computed** → Screenshots compared, metrics calculated
6. **Episode ends** → Results written to JSONL, container cleaned up

---

## Troubleshooting

### "Container not healthy"

```bash
# Check what's wrong
docker logs android-world --tail 50

# Restart the container
docker compose -f docker-compose.ray.yml --profile standalone restart android-world
```

### "CDP connection failed"

The Chrome DevTools Protocol requires `Host: localhost` header:

```bash
# This fails:
curl http://localhost:9224/json/version
# "Host header is specified and is not an IP address or localhost"

# This works:
curl -H 'Host: localhost' http://localhost:9224/json/version
```

If CDP still fails, the browser may need restart:
```bash
docker compose -f docker-compose.ray.yml --profile standalone restart android-world
```

### "Ray connection failed"

Ensure ray-head is running:
```bash
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head
curl http://localhost:8265/api/version
```

### "Code changes not reflected"

**You MUST rebuild after code changes:**
```bash
docker compose -f docker-compose.ray.yml --profile standalone build
```

Then restart containers:
```bash
docker compose -f docker-compose.ray.yml --profile standalone down
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world
```

### "Disk full / WSL2 crash"

Docker images accumulate. Clean up regularly:
```bash
docker system prune -f
docker volume prune -f
docker system df  # Check usage
```

---

## Development Guidelines

### Golden Rules

1. **Everything runs in Docker** - Never run Python scripts directly on host
2. **Always rebuild after changes** - `docker compose build` before testing
3. **Never push to git** - User handles pushes manually
4. **Gemini only** - This project uses Vertex AI Gemini, no other LLMs

### Code Changes Workflow

```bash
# 1. Make code changes
vim w8_rl/skyrl/stub_runner.py

# 2. MANDATORY: Rebuild
docker compose -f docker-compose.ray.yml --profile standalone build

# 3. Run tests
python3 -m pytest tests/lint/ -v

# 4. Run integration test
./scripts/run_design2code_skyrl.sh design2code_0000 --episodes 1 --policy openhands
```

### Adding a New Task

1. Create task directory in `tasks/{task_id}/`
2. Add `taskspec.yaml` with task configuration
3. For Design2Code: add `reference.png` and optionally `reference.html`
4. Test: `./scripts/run_design2code_skyrl.sh {task_id} --episodes 1 --policy openhands`

---

## Project Structure

```
w8_rl/
├── rollout/
│   ├── env_actor.py          # Environment execution (FSM)
│   ├── coordinator.py        # Distributed orchestration
│   └── env_reset.py          # Browser reset utilities
├── skyrl/
│   ├── stub_runner.py        # Main entry point for SkyRL
│   └── env/
│       └── ray_backed_env.py # SkyRL environment adapter
├── openhands/
│   └── agent.py              # Gemini-based code generation
├── rewards/
│   ├── ground_truth.py       # SSIM, CLIP, block/text/color
│   └── chromiumrl.py         # Browser performance metrics
└── browser/
    └── cdp_client.py         # Chrome DevTools Protocol client

scripts/
├── run_design2code_skyrl.sh  # Design2Code via SkyRL
├── run_all_tasks.sh          # General task runner
└── run_design2code_openenv.sh # Design2Code via OpenEnv

tasks/
├── design2code_0000/
│   ├── taskspec.yaml
│   ├── reference.png
│   └── reference.html
└── ...

output/
├── skyrl_results.jsonl       # Episode results
├── skyrl_results.steps.jsonl # Per-step rewards
└── skyrl_results.steps.csv   # CSV for analysis
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
