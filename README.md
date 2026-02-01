# W8-RL (w8-rl)

W8-RL is a **Ray-distributed rollout framework** for web-agent RL that uses **ChromiumRL visual/semantic reward signals** from a real browser (WootzApp). The system runs entirely in Docker and exposes two **commercial-compatibility paths** on top of the same EnvActor core:

- **SkyRL compatibility** (BaseTextEnv interface, Ray-backed)
- **OpenEnv compatibility** (HTTP over Ray Serve)

Both interfaces run the **same task execution path**: tasks are built/started by EnvActor, rendered in the emulator browser, and rewards are computed from ChromiumRL signals + Design2Code ground truth.

---

## Reward Engineering

W8-RL implements state-of-the-art reward engineering based on recent research:

### Rubric-Based Partial Credit (SWE-RM inspired)

Based on [SWE-RM (Dec 2025)](https://arxiv.org/abs/2512.21919), which showed execution-free reward models improve accuracy by +10%.

- **LLM-based fact evaluation**: Each task has a rubric with verifiable facts
- **Partial credit scoring**: Rewards scale with facts satisfied (0.0-1.0)
- **Execution-free mode**: When tests unavailable, rubric becomes primary signal (40% weight)
- **Adaptive weighting**: With tests: 30% test + 15% rubric; without: 40% rubric

### Hard Task Biasing (WebGym inspired)

Based on [WebGym (HuggingFace, 2025)](https://huggingface.co/papers/2601.02439), which showed biased sampling outperforms uniform.

- **70/30 hard/easy split**: 70% of batches come from hard tasks (difficulty >= 5)
- **Difficulty from rubrics**: Fact count determines task difficulty
- **Configurable threshold**: Adjust `--hard-threshold` for your task distribution
- **CLI flags**: `--hard-task-bias 0.7`, `--hard-threshold 5`, `--no-weighted-sampling`

### Reward Signal Weights

**SWE-bench tasks (with tests):**
| Signal | Weight | Source |
|--------|--------|--------|
| Test pass rate | 30% | FAIL_TO_PASS execution |
| Rubric partial credit | 15% | LLM fact evaluation |
| Patch similarity | 15% | Meta SWERL comparison |
| Semantic | 15% | Accessibility tree |
| ChromiumRL | 15% | WootzApp browser signals |
| Visual | 10% | SSIM screenshot |

**SWE-bench tasks (execution-free):**
| Signal | Weight | Source |
|--------|--------|--------|
| Rubric partial credit | 40% | LLM fact evaluation |
| Patch similarity | 20% | Meta SWERL comparison |
| Semantic | 15% | Accessibility tree |
| ChromiumRL | 15% | WootzApp browser signals |
| Visual | 10% | SSIM screenshot |

**Design2Code tasks:**
| Signal | Weight | Source |
|--------|--------|--------|
| Ground truth | 40% | CLIP/SSIM/text match |
| Visual | 20% | SSIM screenshot |
| Semantic | 20% | Accessibility tree |
| ChromiumRL | 20% | WootzApp browser signals |

---

## Quick Start

```bash
# 1. Setup prerequisites
mkdir -p secrets
cp /path/to/gcp-service-account.json secrets/
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/

# 2. Export environment
set -a; source .env; set +a

# 3. Build the stack
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
  UV_HTTP_TIMEOUT=300 docker compose -f docker-compose.ray.yml --profile standalone build

# 4. Run a task
./scripts/train.sh @design2code --policy stub --num-steps 1 --dry-run
```

---

## Contents

- [Training Any Benchmark](#training-any-benchmark)
- [Benchmark Families](#benchmark-families)
- [Adding New Benchmarks](#adding-new-benchmarks)
- [Prerequisites](#prerequisites)
- [Build the Stack](#build-the-stack-required)
- [Architecture](#architecture)
- [Troubleshooting](#troubleshooting)

---

## Training Any Benchmark

Train on any benchmark family with a single command:

```bash
# Train Design2Code
./scripts/train.sh design2code --num-steps 100

# Train SWE-bench
./scripts/train.sh swebench --num-steps 100

# Train your custom benchmark
./scripts/train.sh my_new_benchmark --num-steps 50
```

**All paths are derived automatically** from the benchmark name. The script generates:

```bash
python scripts/train_tinker.py \
  --benchmark-dir benchmarks/design2code \
  --policy-config benchmarks/design2code/policy.json \
  --task-dir benchmarks/design2code/tasks \
  --num-steps 100
```

### Override Any Parameter

```bash
# Override defaults from command line
./scripts/train.sh design2code \
  --model Qwen/Qwen3-8B-Instruct \
  --hard-task-bias 0.8 \
  --group-size 8 \
  --num-steps 200
```

---

## Benchmark Families

Each benchmark is a self-contained directory:

```
benchmarks/
├── design2code/
│   ├── policy.json      # Prompt templates, action format, reward weights
│   ├── config.json      # Training defaults (model, hyperparameters)
│   └── tasks/           # Task directories
│       ├── design2code_0000/
│       │   ├── metadata.json
│       │   ├── reference.png
│       │   └── reference.html
│       └── ...
│
├── swebench/
│   ├── policy.json
│   ├── config.json
│   └── tasks/
│       ├── django__django-10914/
│       │   ├── metadata.json
│       │   └── rubric.json
│       └── ...
│
└── my_new_benchmark/    # Easy to add!
    ├── policy.json
    ├── config.json
    └── tasks/
```

### File Descriptions

| File | Purpose |
|------|---------|
| `policy.json` | LLM prompts, action format, reward configuration |
| `config.json` | Training defaults (model, hyperparameters, sampling) |
| `tasks/` | Task directories with metadata.json each |

---

## Adding New Benchmarks

### 1. Create Directory Structure

```bash
mkdir -p benchmarks/my_benchmark/tasks
```

### 2. Create policy.json

```json
{
  "name": "my_benchmark",
  "description": "My custom benchmark",
  "task_type": "custom",

  "model": {
    "name": "Qwen/Qwen3-4B-Instruct-2507",
    "max_tokens": 8192,
    "stop_sequences": ["</action>"]
  },

  "prompts": {
    "system": "You are an AI assistant. Output actions in <action>{...}</action> tags.",
    "user_template": "{problem_statement}"
  },

  "action": {
    "format": "json_tagged",
    "tag": "action"
  },

  "rewards": {
    "weights": {
      "primary_signal": 0.6,
      "secondary_signal": 0.4
    }
  }
}
```

### 3. Create config.json

```json
{
  "name": "my_benchmark",
  "description": "My custom benchmark for XYZ tasks",

  "training": {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "max_tokens": 8192,
    "group_size": 4,
    "groups_per_batch": 4,
    "learning_rate": 4e-5,
    "num_steps": 100
  },

  "sampling": {
    "hard_task_bias": 0.7,
    "hard_threshold": 5
  },

  "output": {
    "dir": "output/my_benchmark"
  }
}
```

### 4. Add Tasks

Each task needs `metadata.json`:

```json
{
  "instance_id": "my_task_001",
  "problem_statement": "Description of what to do...",
  "difficulty": 5,
  "max_steps": 30
}
```

### 5. Train!

```bash
./scripts/train.sh my_benchmark --num-steps 10 --dry-run  # Validate
./scripts/train.sh my_benchmark --num-steps 100           # Train
```

---

## Important: Use the Scripts

**Do not run `docker compose` manually** unless you explicitly export `DOCKER_GID` first.

Use the unified training script:
```bash
./scripts/train.sh <benchmark> [options]
```

Or for evaluation:
- `./scripts/run_all_tasks.sh` — SWE-bench evaluation

If you *must* run compose directly:
```bash
export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world
```

---

## Prerequisites

1. **GCP Service Account** (for Gemini)
```bash
mkdir -p secrets
cp /path/to/your-service-account.json secrets/gcp-service-account.json
```

2. **WootzApp APK** (ChromiumRL-enabled browser)
```bash
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
```

3. **Docker** (BuildKit enabled), x86_64 host, 16GB+ RAM.

---

## Build the Stack (Required)

Everything runs in Docker. Build once before any runs:

```bash
set -a; source .env; set +a
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
  UV_HTTP_TIMEOUT=300 docker compose -f docker-compose.ray.yml --profile standalone build
```

This builds:
- `ray-head` (Ray cluster coordinator + Ray Serve)
- `ray-worker` (evaluation + OpenHands)
- `android-world` (Android emulator + WootzApp)

---

## SWE-bench Training

### Quick Start

```bash
# Run single task
./scripts/run_all_tasks.sh --task django__django-10914

# Run multiple tasks
./scripts/run_all_tasks.sh --limit 5
```

### Training with Hard Task Biasing

```bash
./scripts/train.sh @swebench \
    --limit 20 \
    --hard-task-bias 0.7 \
    --hard-threshold 5 \
    --group-size 4 \
    --num-steps 100
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--hard-task-bias` | 0.7 | Fraction of hard tasks per batch |
| `--hard-threshold` | 5 | Difficulty >= threshold = "hard" |
| `--no-weighted-sampling` | false | Disable difficulty biasing |
| `--min-difficulty` | None | Filter tasks by min difficulty |
| `--max-difficulty` | None | Filter tasks by max difficulty |
| `--group-size` | 4 | GRPO K (rollouts per task) |
| `--learning-rate` | 4e-5 | Adam learning rate |

### Rubric Generation

Tasks need rubrics for partial credit. Generate them:

```bash
# Inside ray-worker container
python -c "
import asyncio
from pathlib import Path
from w8_rl.rewards.rubric_generator import RubricGenerator, generate_rubric_for_task

async def main():
    generator = RubricGenerator()
    for task_dir in Path('tasks').iterdir():
        if task_dir.is_dir() and not task_dir.name.startswith('.'):
            await generate_rubric_for_task(task_dir, generator)

asyncio.run(main())
"
```

---

## Design2Code Training

### Quick Sanity Run

```bash
./scripts/train.sh @design2code \
    --limit 2 \
    --group-size 2 \
    --groups-per-batch 1 \
    --num-steps 1 \
    --max-tokens 1024 \
    --policy stub \
    --dry-run
```

### Full Training Run

```bash
./scripts/train.sh @design2code \
    --limit 12 \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --learning-rate 4e-5 \
    --lora-rank 32 \
    --group-size 4 \
    --groups-per-batch 2 \
    --max-tokens 4096 \
    --num-steps 10 \
    --output-dir output/tinker_train
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `Qwen/Qwen3-4B-Instruct-2507` | Base model |
| `--learning-rate` | `4e-5` | Adam learning rate |
| `--lora-rank` | `32` | LoRA rank |
| `--group-size` | `8` | Rollouts per task (GRPO K) |
| `--groups-per-batch` | `4` | Tasks per training step |
| `--max-tokens` | `24576` | Max generation tokens |
| `--num-steps` | `100` | Training steps |

---

## Task Configuration

### Task Structure

```
tasks/
├── django__django-10914/
│   ├── metadata.json      # Task metadata
│   └── rubric.json        # Generated rubric (for partial credit)
├── design2code_0000/
│   ├── reference.png      # Target screenshot
│   ├── reference.html     # Reference HTML
│   ├── metadata.json      # Task config
│   └── rubric.json        # Generated rubric
└── canary_click/
    └── ...
```

### Rubric Format

```json
{
  "task_id": "django__django-10914",
  "task_type": "swe-bench",
  "difficulty": 5,
  "fact_groups": [
    {
      "name": "correctness",
      "facts": [
        {"id": "test_1", "description": "Fix handles edge case", "weight": 1.0},
        {"id": "test_2", "description": "No regression", "weight": 1.0}
      ]
    }
  ]
}
```

---

## Policy Configuration

Policies define how the LLM agent behaves for different task types. They are stored inside each benchmark directory.

### Policy Location

```
benchmarks/
├── design2code/
│   ├── policy.json      # Design2Code policy
│   ├── config.json      # Training defaults
│   └── tasks/
└── swebench/
    ├── policy.json      # SWE-bench policy
    ├── config.json      # Training defaults
    └── tasks/
```

### What is a Policy?

A **policy** is the "brain" that decides what actions to take:

```
┌─────────────────────────────────────────────────────────────┐
│                    Training Loop                             │
│                                                              │
│   ┌─────────┐    ┌──────────┐    ┌─────────┐    ┌────────┐ │
│   │  Task   │───▶│  Policy  │───▶│ Action  │───▶│ Reward │ │
│   │(SWE-bug)│    │  (LLM)   │    │ (code)  │    │(0-1.0) │ │
│   └─────────┘    └──────────┘    └─────────┘    └────────┘ │
│                       │                              │      │
│                       │      Gradient Update         │      │
│                       └──────────────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

| Policy Type | Description |
|-------------|-------------|
| `stub` | Mock policy for testing (returns dummy responses) |
| `tinker` | Real LLM via Tinker API (requires API key) |
| `openhands` | OpenHands agent (open-source) |

### Policy Configuration Format

```json
{
  "name": "design2code",
  "task_type": "design2code",

  "model": {
    "name": "Qwen/Qwen3-4B-Instruct-2507",
    "max_tokens": 8192,
    "temperature": 0.7,
    "stop_sequences": ["</action>"]
  },

  "prompts": {
    "system": "You are an expert web developer...",
    "user_template": "Generate HTML for: {problem_statement}",
    "few_shot_examples": [...]
  },

  "action": {
    "format": "json_tagged",
    "tag": "action",
    "schema": {"type": "object", "required": ["type", "content"]}
  },

  "training": {
    "group_size": 4,
    "batch_size": 8,
    "learning_rate": 4e-5,
    "hard_task_bias": 0.7
  },

  "rewards": {
    "type": "design2code_ground_truth",
    "weights": {"clip_similarity": 0.4, "text_match": 0.2, ...}
  }
}
```

### Using Policies in Training

```python
from w8_rl.tinker.policy_config import load_policy

# Load by name
policy = load_policy("design2code")

# Get prompts
system_prompt = policy.get_system_prompt()
user_prompt = policy.format_user_prompt(task_metadata)

# Get training config
print(policy.training.group_size)  # 4
print(policy.training.hard_task_bias)  # 0.7

# Parse model output
action = policy.parse_action(model_output)
# Returns: {"type": "submit", "content": "<html>..."}
```

### Creating a Custom Policy

```bash
# Inside container
python -c "
from w8_rl.tinker.policy_config import create_policy_template

create_policy_template(
    name='my_custom_policy',
    task_type='custom',
    output_dir='policies/my_custom_policy'
)
"
```

Then edit `policies/my_custom_policy/policy.json` with your:
- System prompt
- User template
- Action schema
- Training hyperparameters
- Reward weights

### Built-in Policies

#### Design2Code (`policies/design2code/policy.json`)

For generating HTML/CSS from screenshots:
- **Single-step**: Submit complete HTML immediately
- **High max_tokens**: 8192 (HTML generation needs space)
- **Reward weights**: 40% CLIP, 20% text, 20% layout, 10% size, 10% pixel

#### SWE-bench (`policies/swebench/policy.json`)

For fixing bugs in Python repositories:
- **Multi-step**: Navigate → read → submit patch → finish
- **High max_tokens**: 24576 (complex codebases)
- **Reward weights**: With tests (30% test, 15% rubric, 15% patch) or execution-free (40% rubric)

### Action Format

All policies output actions in tagged JSON:

```
<action>{"type": "submit", "content": "<html>...</html>"}</action>
```

Available action types by task:

| Task Type | Actions |
|-----------|---------|
| Design2Code | `submit` (HTML content) |
| SWE-bench | `navigate`, `click`, `type`, `scroll`, `submit`, `finish` |
| Canary | `click`, `type`, `scroll` |

---

## Outputs & Reward Curves

### SkyRL Output (`output/instances/`)

```
output/instances/{task_id}/attempt_{N}/
├── agent_patch.diff          # Agent's generated code
├── rewards.json              # All reward signals
├── tree_agent.json           # Accessibility tree
├── reference_screenshot.png  # Target image
└── generated_screenshot.png  # Agent's rendered output
```

### Training Metrics (`output/tinker_train/`)

```
output/tinker_train/
├── metrics.jsonl             # Per-step metrics
├── training_summary.json     # Final summary
└── trajectories/             # Raw trajectory data
```

### Example Metrics

```json
{
  "step": 10,
  "reward/mean": 0.591,
  "reward/min": 0.32,
  "reward/max": 0.89,
  "loss": 0.0234,
  "grad_norm": 1.23,
  "hard_task_ratio": 0.71
}
```

---

## Architecture

All interfaces run **through EnvActor** and the emulator browser:

```
┌─────────────────────────────────────────────────────────────────┐
│                        W8-RL Architecture                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │   SkyRL     │    │   OpenEnv   │    │   Tinker    │         │
│  │ (BaseTextEnv)│    │ (HTTP/REST) │    │  (GRPO RL)  │         │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘         │
│         │                  │                  │                 │
│         └──────────────────┼──────────────────┘                 │
│                            ▼                                    │
│                    ┌───────────────┐                            │
│                    │   EnvActor    │                            │
│                    │  (Ray Actor)  │                            │
│                    └───────┬───────┘                            │
│                            │                                    │
│         ┌──────────────────┼──────────────────┐                 │
│         ▼                  ▼                  ▼                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │Task Container│    │  WootzApp   │    │   Rewards   │         │
│  │  (Docker)   │    │  (Android)  │    │  Collector  │         │
│  └─────────────┘    └─────────────┘    └──────┬──────┘         │
│                                               │                 │
│                     ┌─────────────────────────┼─────────┐       │
│                     ▼           ▼             ▼         ▼       │
│              ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │
│              │ChromiumRL│ │ Semantic │ │  Visual  │ │ Rubric │ │
│              │ Signals  │ │  (A11y)  │ │  (SSIM)  │ │ (LLM)  │ │
│              └──────────┘ └──────────┘ └──────────┘ └────────┘ │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Reward Collection Flow

1. **Test Execution**: Run FAIL_TO_PASS tests (SWE-bench)
2. **Patch Similarity**: Compare agent patch to gold patch
3. **Rubric Evaluation**: LLM-based fact checking for partial credit
4. **Visual Rewards**: Screenshot SSIM, accessibility tree, ChromiumRL signals
5. **Reward Aggregation**: Weighted combination based on task type

---

## File Glossary

### Core Rollout
- `w8_rl/rollout/env_actor.py` — EnvActor FSM + ChromiumRL integration
- `w8_rl/rollout/coordinator.py` — Ray orchestration
- `w8_rl/rollout/inference_router.py` — per-node batch router

### Rewards
- `w8_rl/rewards/rubric_evaluator.py` — LLM-based fact evaluation
- `w8_rl/rewards/rubric_generator.py` — Rubric generation from tasks
- `w8_rl/openhands/reward_collector.py` — Unified reward collection

### Tinker RL
- `w8_rl/tinker/dataset.py` — Task batching with hard task biasing
- `w8_rl/tinker/training.py` — GRPO training utilities
- `w8_rl/tinker/policy_config.py` — Policy configuration loader
- `scripts/train_tinker.py` — Unified training script

### Policies
- `policies/design2code/policy.json` — Design2Code policy (HTML generation)
- `policies/swebench/policy.json` — SWE-bench policy (bug fixing)

### Compatibility Layers
- `w8_rl/skyrl/env/ray_backed_env.py` — BaseTextEnv adapter
- `w8_rl/openenv/serve_app.py` — Ray Serve HTTP app

---

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `PermissionError: /var/run/docker.sock` | Use scripts or export `DOCKER_GID` |
| Ray not reachable | Scripts start `ray-head` automatically |
| CDP not ready | Wait for `android-world` healthy status |
| Rubric evaluation fails | Check `GOOGLE_CLOUD_PROJECT` env var |
| Low rewards | Verify rubrics exist (`rubric.json` in task dir) |

### Debug Commands

```bash
# Check CDP connection
curl http://localhost:9224/json/version

# Check Ray dashboard
curl http://localhost:8265/api/version

# View training metrics
cat output/tinker_train/metrics.jsonl | jq -s 'map(.["reward/mean"]) | add / length'
```

---

## Development Guidelines

- All runtime bugs must be paired with a lint rule (see `tests/lint/`)
- No local Ray fallback allowed (must connect to cluster)
- All runs must happen inside Docker containers
- Rebuild containers after code changes: `docker compose ... build`

---

## Research References

- [SWE-RM (Dec 2025)](https://arxiv.org/abs/2512.21919) — Execution-free reward models
- [DeepSWE (Together AI)](https://together.ai/blog/deepswe) — Sparse RL training
- [WebGym (HuggingFace)](https://huggingface.co/papers/2601.02439) — Hard task biasing
- [SWE-RL (Meta)](https://arxiv.org/abs/2502.18449) — Rule-based similarity rewards
