# SkyRL: Multi-Signal Reward Training for Code Fixing Agents

**Training AI agents to fix bugs using visual, semantic, and browser performance signals.**

A research infrastructure for evaluating and training code-fixing agents on SWE-bench using multi-signal rewards collected from a real Android browser via Chrome DevTools Protocol (CDP).

---

## Quick Start

```bash
# 1. Prerequisites
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
cp /path/to/gcp-service-account.json secrets/
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

# 2. Run all tasks (pure Docker flow)
./scripts/run_all_tasks.sh

# 3. Run a single task
./scripts/run_all_tasks.sh --task django__django-10914

# 4. Check results
cat output/summary.json | python -m json.tool
```

---

## Architecture

Everything runs in Docker containers. No infrastructure runs on the host.

```
Host Machine
└── ./scripts/run_all_tasks.sh
    └── docker compose -f docker-compose.ray.yml --profile standalone
        ├── ray-worker container    # Runs CLI, spawns task containers
        │   └── swe-rl execute      # Builds images, collects rewards
        ├── android-world           # Emulator + WootzApp + CDP
        │   └── ChromiumRL          # Visual/semantic/performance signals
        └── task containers         # Per-task web servers (sibling containers)
            └── Django/Sphinx/etc   # Serve on port 8000
```

### Key Design Principles

1. **Pure Docker flow** - Everything runs in containers via Docker socket
2. **Emulator restart between tasks** - Ensures clean browser state
3. **Self-contained task directories** - Each task has Dockerfile + metadata.json
4. **5 reward signals** - Visual, semantic, ChromiumRL, patch similarity, test

---

## Two-Phase Workflow

### Phase 1: Build (Generate Task Directories)

```bash
# Build from SWE-bench dataset
swe-rl build --source swebench --limit 10

# Build single task
swe-rl build --source swebench --task django__django-10914
```

This creates self-contained task directories:
```
tasks/{instance_id}/
├── Dockerfile           # Builds task container
├── metadata.json        # Task specification (tests, problem, etc.)
├── patches/fix.patch    # Gold patch for comparison
└── Dockerfile.gold      # Pre-fixed container (optional)
```

### Phase 2: Execute (Run Evaluations)

```bash
# Execute via the run script (RECOMMENDED)
./scripts/run_all_tasks.sh

# Execute single task
./scripts/run_all_tasks.sh --task django__django-10914

# Or via docker compose directly
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
  swe-rl execute --task django__django-10914
```

---

## Multi-Signal Rewards

The system collects **5 reward categories**:

| Category | Weight | Source | What It Measures |
|----------|--------|--------|------------------|
| **Visual** | 10% | SSIM screenshot | Perceptual pixel similarity |
| **Semantic** | 28% | Accessibility tree | Role distribution, text, landmarks |
| **ChromiumRL** | 14% | Custom CDP domain | Layout timing, CLS, compositor |
| **Patch Similarity** | 28% | difflib | Code similarity to gold patch |
| **Test** | 20% | FAIL_TO_PASS | Whether tests pass after patch |

### Example Output

```
================================================================================
INSTANCE: django__django-10914 | Attempt 1 | Temperature: 0.0
================================================================================

REWARD BREAKDOWN:
-----------------
[OK] Visual (SSIM):           0.9997
[OK] Semantic:
      role_distribution:     1.0000
      text_content:          1.0000
      interactive:           1.0000
      TOTAL:                 1.0000
[OK] ChromiumRL:
      layout_timing:         0.0000
      cls_attribution:       0.0000
      compositor:            0.0000
      touch_fidelity:        1.0000
      TOTAL:                 0.2000
[OK] Patch Similarity:        0.0000
[OK] Test (FAIL_TO_PASS):
      passed:                97/1
      is_resolved:           FALSE

COMBINED REWARD:             39.0800
STATUS:                      ALL REWARDS GENERATED OK
================================================================================
```

---

## Latest Test Results (January 2026)

| Task | Status | Visual | Semantic | ChromiumRL | Combined |
|------|--------|--------|----------|------------|----------|
| django__django-10914 | PASSED | 0.9998 | 1.0000 | 0.2000 | 39.0800 |
| django__django-10973 | PASSED (resolved) | 0.9990 | 1.0000 | 0.0500 | 0.6574 |
| sphinx-doc__sphinx-9320 | PASSED | 0.9963 | 0.9500 | 0.2000 | - |
| django__django-10097 | PASSED | 0.9983 | 1.0000 | 0.2000 | 1.3550 |
| django__django-10554 | PASSED (resolved) | 0.9979 | 1.0000 | 0.2000 | 0.6798 |
| django__django-10880 | PASSED (resolved) | 0.9977 | 1.0000 | 0.2000 | 0.6798 |

**6/6 tasks passed** - All 5 reward signals collecting at 100% success rate.

---

## Directory Structure

```
SkyRL/
├── docker-compose.ray.yml       # Main compose file
├── Dockerfile.ray-worker        # Ray worker with Docker-in-Docker
├── scripts/
│   └── run_all_tasks.sh         # Main entry point
│
├── swe_rl/
│   ├── openhands/               # CLI and evaluation
│   │   ├── cli.py               # swe-rl command
│   │   ├── evaluator.py         # Best-of-K orchestrator
│   │   └── reward_collector.py  # Multi-signal rewards
│   │
│   └── tasks/                   # Build/Execute separation
│       ├── spec.py              # TaskSpec runtime model
│       ├── executor.py          # Source-agnostic executor
│       └── builders/            # Task builders
│           ├── swebench.py      # SWE-bench builder
│           ├── github.py        # GitHub repo builder
│           └── custom.py        # Custom Dockerfile builder
│
├── tasks/                       # Pre-built task directories
│   ├── django__django-10914/
│   │   ├── Dockerfile
│   │   └── metadata.json
│   └── ...
│
├── android_world/               # Android emulator
│   └── docker_setup/apks/       # WootzApp APK
│
└── output/                      # Results
    └── summary.json
```

---

## CLI Commands

```bash
# Build commands
swe-rl build --source swebench --limit 10
swe-rl build --source swebench --task django__django-10914
swe-rl build --source github --repo owner/repo --ref commit

# Execute commands
swe-rl execute --task django__django-10914
swe-rl execute --all --limit 10
swe-rl execute --list           # List available tasks
swe-rl execute --check          # Pre-flight checks only

# Validation
swe-rl validate --task django__django-10914
swe-rl validate --all
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CDP_URL` | `http://android-world:9224` | Chrome DevTools Protocol endpoint |
| `ANDROID_CONTAINER` | `android-world` | Android container name |
| `DOCKER_NETWORK` | `ray-swe-rl` | Docker network name |
| `SWE_RL_TASKS_DIR` | `/home/ray/app/tasks` | Tasks directory inside container |
| `DOCKER_BUILDKIT` | `1` | Enable BuildKit for image builds |

### Docker Compose Profiles

```bash
# Standalone mode (single worker + emulator)
docker compose -f docker-compose.ray.yml --profile standalone up -d

# Full Ray cluster
docker compose -f docker-compose.ray.yml up -d
```

---

## Debugging

```bash
# Check container status
docker compose -f docker-compose.ray.yml --profile standalone ps

# View ray-worker logs
docker compose -f docker-compose.ray.yml logs ray-worker

# Test CDP connection
curl -s http://localhost:9224/json/version

# Interactive shell in ray-worker
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker bash
```

---

## Adding New Tasks

1. **Create task directory**:
```bash
mkdir -p tasks/myrepo__myproject-1234
```

2. **Create Dockerfile**:
```dockerfile
# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /testbed
RUN git clone https://github.com/myrepo/myproject.git .
RUN git checkout <base_commit>

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e .

EXPOSE 8000
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
```

3. **Create metadata.json**:
```json
{
  "instance_id": "myrepo__myproject-1234",
  "problem_statement": "Bug description...",
  "test_cmd": "cd /testbed && python tests/runtests.py mymodule",
  "fail_to_pass": "[\"test_something\"]",
  "pass_to_pass": "[]",
  "serve_cmd": "python manage.py runserver 0.0.0.0:8000",
  "serve_port": 8000
}
```

4. **Run**:
```bash
./scripts/run_all_tasks.sh --task myrepo__myproject-1234
```

---

## Known Gotchas

### 1. Must Rebuild Container After Code Changes

```bash
# ALWAYS run after modifying swe_rl/:
docker compose -f docker-compose.ray.yml --profile standalone build ray-worker
```

### 2. Emulator Must Restart Between Tasks

The script handles this automatically. Never try to optimize by keeping emulator running.

### 3. Docker Socket Permissions

The ray-worker needs access to Docker socket. The compose file adds the correct group:
```yaml
group_add:
  - "118"  # Docker socket GID on host
```

### 4. BuildKit Required

Task Dockerfiles use `--mount=type=cache`. BuildKit must be enabled:
```yaml
environment:
  - DOCKER_BUILDKIT=1
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
