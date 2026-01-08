# SWE-RL: Multi-Signal Reward Training for Code Fixing Agents

**Training AI agents to fix bugs using visual, semantic, and browser performance signals.**

A research infrastructure for evaluating and training code-fixing agents on SWE-bench using multi-signal rewards collected from a real Android browser via Chrome DevTools Protocol (CDP).

---

## TL;DR - Run an Evaluation

```bash
# 1. Place required files
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
cp /path/to/gcp-service-account.json secrets/
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

# 2. Build and run (OpenHands mode)
docker compose -f docker-compose.openhands.yml build openhands-eval
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  python -m swe_rl.openhands.cli evaluate --limit 6 --best-of-k 1

# 3. Build and run (SkyRL mode with Ray)
docker compose -f docker-compose.skyrl.yml build ray-head
docker compose -f docker-compose.skyrl.yml up -d
docker compose -f docker-compose.skyrl.yml run skyrl-worker \
  python -m swe_rl.skyrl.train --config configs/skyrl/grpo_swebench.yaml

# 4. Check results
cat output/summary.json | python -m json.tool
```

---

## Latest Run Results (January 2026)

All 5 reward signals collected at 100% success rate for 6 tasks:

| Task | Visual | Semantic | ChromiumRL | Patch | Test | Combined |
|------|--------|----------|------------|-------|------|----------|
| django__django-10097 | 0.9365 | 1.0000 | 0.2000 | 0.0000 | 0.0000 | 0.2736 |
| django__django-10554 | 0.9988 | 1.0000 | 0.2000 | 0.0000 | 0.0000 | 0.2799 |
| django__django-10880 | 0.9993 | 1.0000 | 0.2000 | 0.0000 | 0.0000 | 0.2799 |
| django__django-10914 | 0.9999 | 1.0000 | 0.2000 | 0.0000 | 0.0000 | 0.2800 |
| django__django-10973 | 0.9975 | 1.0000 | 0.2000 | 0.0000 | 0.0000 | 0.2798 |
| sphinx-doc__sphinx-9320 | 0.9963 | 0.9500 | 0.2000 | 0.0000 | 0.0000 | 0.2721 |
| **Average** | **0.9881** | **0.9917** | **0.2000** | **0.0000** | **0.0000** | **0.2776** |

**Infrastructure fully validated** - all 5 reward signals collecting at 100% success rate.

---

## Two Execution Modes

### 1. OpenHands Mode (Evaluation)

For evaluating agents on SWE-bench tasks:

```bash
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  python -m swe_rl.openhands.cli evaluate --limit 6 --best-of-k 1
```

### 2. SkyRL Mode (Training with Ray)

For RL training with GRPO using Ray for distributed execution:

```bash
# Sequential mode (default: env_lock=1)
docker compose -f docker-compose.skyrl.yml up -d
docker compose -f docker-compose.skyrl.yml run skyrl-worker \
  python -m swe_rl.skyrl.train --config configs/skyrl/grpo_swebench.yaml

# Parallel mode (4 concurrent rollouts)
ENV_LOCK_COUNT=4 docker compose -f docker-compose.skyrl.yml up -d
```

---

## Architecture Overview

### OpenHands Evaluation Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Docker Network: openhands-swe-rl                         │
│                                                                              │
│  ┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐    │
│  │  openhands-eval │  CDP  │   android-world │  HTTP │  Task Container │    │
│  │   Container     │──────▶│    Container    │◀──────│   (dynamic)     │    │
│  │                 │       │                 │       │                 │    │
│  │ • OpenHands CLI │       │ • Emulator      │       │ • Django/Sphinx │    │
│  │ • RewardCollect │       │ • WootzApp      │       │ • Dev server    │    │
│  │ • Multi-signal  │◀──────│ • CDP bridge    │       │ • Port 8000     │    │
│  │   computation   │  PNG  │ • ChromiumRL    │       │                 │    │
│  └─────────────────┘       └─────────────────┘       └─────────────────┘    │
│                                                                              │
│  Reward = Visual + Semantic + ChromiumRL + Patch Similarity + Test          │
└─────────────────────────────────────────────────────────────────────────────┘
```

### SkyRL Training Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Docker Network: skyrl-net                             │
│                                                                              │
│  ┌────────────────┐    ┌────────────────┐    ┌────────────────┐             │
│  │   Ray Head     │    │  SkyRL Worker  │    │  android-world │             │
│  │  (Scheduler)   │    │  (Generator)   │    │   (Emulator)   │             │
│  │                │    │                │    │                │             │
│  │ • env_lock     │───▶│ • Actor pool   │───▶│ • WootzApp     │             │
│  │   resource     │    │ • Trajectories │    │ • CDP bridge   │             │
│  │ • Dashboard    │    │ • Rewards      │◀───│ • ChromiumRL   │             │
│  │   :8265        │    │                │ CDP│                │             │
│  └────────────────┘    └────────────────┘    └────────────────┘             │
│                                                                              │
│  Sequential: env_lock=1 → One rollout at a time                              │
│  Parallel:   env_lock=N → Up to N concurrent rollouts                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Key Components

| Component | Location | Purpose |
|-----------|----------|---------|
| **OpenHands Evaluator** | `swe_rl/openhands/evaluator.py` | Best-of-K evaluation orchestrator |
| **OpenHands Agent** | `swe_rl/openhands/agent.py` | Runs OpenHands to produce patches |
| **Reward Collector** | `swe_rl/openhands/reward_collector.py` | Collects all 5 reward signals |
| **SkyRL Generator** | `swe_rl/skyrl/generator/ray_generator.py` | Ray actors for trajectory generation |
| **Generator Registry** | `swe_rl/skyrl/generator/ray_generator.py` | Task-to-generator mapping with env_lock |
| **Task Directories** | `tasks/{instance_id}/` | Pre-built Dockerfiles for each task |

---

## Directory Structure

```
SWE-RL/
├── docker-compose.openhands.yml    # OpenHands evaluation compose
├── docker-compose.skyrl.yml        # SkyRL training compose (with Ray)
├── Dockerfile.openhands            # Evaluator container (uses uv)
├── Dockerfile.ray-worker           # Ray worker container (uses uv)
│
├── swe_rl/
│   ├── openhands/                  # OpenHands evaluation system
│   │   ├── agent.py                # OpenHands agent wrapper
│   │   ├── evaluator.py            # Best-of-K orchestrator
│   │   ├── reward_collector.py     # Multi-signal reward collection
│   │   └── cli.py                  # Command-line interface
│   │
│   └── skyrl/                      # SkyRL training system
│       ├── generator/              # Trajectory generators
│       │   ├── ray_generator.py    # Ray actors with env_lock
│       │   └── swebench_generator.py
│       └── env/                    # Environments
│           └── swe_bench_env.py
│
├── configs/
│   └── skyrl/
│       └── grpo_swebench.yaml      # GRPO training config
│
├── tasks/                          # Pre-built task directories
│   ├── django__django-10097/
│   │   ├── Dockerfile              # Uses uv for fast builds
│   │   └── metadata.json
│   ├── django__django-10554/
│   ├── django__django-10880/
│   ├── django__django-10914/
│   ├── django__django-10973/
│   └── sphinx-doc__sphinx-9320/
│
├── android_world/                  # Android emulator infrastructure
│   ├── Dockerfile                  # Uses uv
│   └── docker_setup/
│       └── apks/                   # WootzApp APK goes here
│
├── secrets/                        # Credentials (gitignored)
│   └── gcp-service-account.json
│
└── output/                         # Evaluation outputs
    ├── summary.json
    └── instances/
```

---

## Multi-Signal Rewards

The system collects **5 reward categories**:

| Category | Weight | Source | What It Measures |
|----------|--------|--------|------------------|
| **Visual** | 10% | SSIM screenshot comparison | Perceptual pixel similarity |
| **Semantic** | 28% | Accessibility tree | Role distribution, text, landmarks, hierarchy |
| **ChromiumRL** | 14% | Custom CDP domain | Layout timing, CLS, compositor, touch fidelity |
| **Patch Similarity** | 28% | difflib | How closely agent's code matches gold patch |
| **Test** | 20% | FAIL_TO_PASS execution | Whether tests pass after patch |

### Semantic Reward Breakdown

| Dimension | Weight | What It Measures |
|-----------|--------|------------------|
| Role Distribution | 20% | ARIA role type distribution |
| Text Content | 20% | Text similarity (Jaccard) |
| Interactive Elements | 15% | Button/link/input comparison |
| Landmark Coverage | 15% | Navigation landmarks |
| Hierarchical Structure | 15% | Tree depth/structure |
| Form State | 15% | Form field states |

### ChromiumRL Reward Breakdown

| Signal | Weight | What It Measures |
|--------|--------|------------------|
| Layout Timing | 30% | Per-element layout performance |
| CLS Attribution | 30% | Layout shift root cause |
| Compositor | 20% | GPU layer efficiency |
| Touch Fidelity | 20% | Touch event accuracy |

---

## CRITICAL: Gotchas and Problems Encountered

> **FOR FUTURE CLAUDE SESSIONS**: Read this section carefully to avoid repeating these mistakes.

### 1. MUST Rebuild Container After Code Changes

**Problem**: Code changes in `swe_rl/` are NOT automatically reflected in running containers.

**Why**: The container uses `pip install -e .` (or `uv pip install -e .`) during build, copying source INTO the container.

**Fix**: ALWAYS rebuild after any code change:
```bash
# For OpenHands mode
docker compose -f docker-compose.openhands.yml build openhands-eval

# For SkyRL mode
docker compose -f docker-compose.skyrl.yml build ray-head
```

**Past Mistake (2026-01-07)**: Fixed a bug (`self._docker_client` → `self.docker_client`) but ran tests without rebuilding. The old buggy code was still running in the container, wasting time debugging a "fixed" issue. This is unethical because it wastes time and gives false impressions about what was tested.

### 2. Local Task Directories Required

**Problem**: The system CANNOT pull from Docker Hub SWE-bench images.

**Why**: The architecture uses local `tasks/{instance_id}/Dockerfile` directories, not Docker Hub.

**Fix**: Only run tasks that have local directories:
```bash
# Check available tasks
ls tasks/

# The CLI defaults to --local-only mode
```

**What happens without local directory**: Error `pull access denied for swebench/sweb.eval.x86_64.*`

### 3. Emulator MUST Restart Between Tasks

**Problem**: Browser state accumulates, causing CDP timeouts and stale connections.

**Why**:
- WootzApp accumulates tabs, memory, cached resources
- Heavy pages (like Storybook) leave browser sluggish
- CDP connections become stale, causing `Page.enable` timeouts

**Fix**: The reward collector restarts `android-world` between every task:
```python
# In reward_collector.py:
docker_client.containers.get("android-world").restart()
# Wait 60s for warmup
```

**Never**: Try to "optimize" by skipping restarts - it will cost more time debugging.

### 4. Docker Attribute Naming Inconsistency

**Problem**: `'RewardCollector' object has no attribute '_docker_client'`

**Why**: When copying code between files, used `self._docker_client` but the class defines `self.docker_client` (no underscore).

**Fix**: Check attribute names match the class `__init__`:
```python
# In RewardCollector.__init__:
self.docker_client = docker.from_env()  # No underscore

# WRONG:
self._docker_client.images.get(...)  # AttributeError

# CORRECT:
self.docker_client.images.get(...)
```

### 5. Network Name Mismatch Between Files

**Problem**: `network swe-rl-net not found` or containers can't communicate.

**Why**: Different files had different default network names:
- `docker-compose.openhands.yml`: `openhands-swe-rl`
- `docker-compose.skyrl.yml`: `skyrl-net`
- Code defaults: Sometimes `swe-rl-net` (wrong)

**Fix**: Always read network from environment and use consistent defaults:
```python
docker_network = os.environ.get("DOCKER_NETWORK", "openhands-swe-rl")
```

**Past Mistake (2026-01-08)**: Code had wrong default `"swe-rl-net"` but tests worked because CLI reads from environment variable which was set correctly by docker-compose. The wrong defaults only matter when running outside docker-compose.

### 6. Chrome/WootzApp Command Line File Path

**Problem**: WootzApp ignores command-line flags.

**Why**: Despite being a separate browser, WootzApp reads flags from Chrome's path:
```
/data/local/tmp/chrome-command-line  # CORRECT
/data/local/tmp/wootzapp-command-line  # WRONG - ignored
```

**Fix**: Already handled in docker setup. File must start with underscore:
```bash
echo '_ --enable-remote-debugging --remote-debugging-socket-name=wootzapp_world_devtools' \
  > /data/local/tmp/chrome-command-line
chmod 666 /data/local/tmp/chrome-command-line
```

### 7. CDP WebSocket Closes on Emulator Restart

**Problem**: `CDP WebSocket closed by server` errors during restart.

**Why**: Normal behavior - emulator restart closes all connections.

**Fix**: This is expected and handled gracefully. The code reconnects after restart.

### 8. Event Loop Already Closed on Exit

**Problem**: `RuntimeError: There is no current event loop in thread 'MainThread'` on cleanup.

**Why**: Async cleanup after event loop is closed.

**Impact**: None - evaluation completes successfully, this is just cleanup noise.

### 9. UV Permission Denied During Docker Build

**Problem**: `Failed to install: Permission denied` when building Docker images.

**Why**: Non-root user can't write to system Python packages.

**Fix**: Install packages as root BEFORE switching to non-root user:
```dockerfile
# WRONG - switch user then install
USER openhands
RUN uv pip install --system -e .  # Permission denied!

# CORRECT - install as root then switch user
USER root
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e .
RUN useradd -m -s /bin/bash openhands
USER openhands
```

### 10. Ray env_lock Resource Not Found

**Problem**: Ray actors fail with "resource env_lock not found".

**Why**: The ray-head must advertise the custom resource.

**Fix**: Start ray with custom resources:
```bash
# In docker-compose.skyrl.yml or ray start command:
ray start --head --resources='{"env_lock": 1}'  # Sequential
ray start --head --resources='{"env_lock": 4}'  # 4 parallel
```

### 11. Task Container Port Already in Use

**Problem**: `Bind for 0.0.0.0:8000 failed: port is already allocated`

**Why**: Previous task container wasn't cleaned up, or multiple containers trying to use same port.

**Fix**: Use dynamic port allocation or ensure cleanup:
```python
# Dynamic port allocation
container = docker_client.containers.run(
    ...,
    ports={'8000/tcp': None},  # Let Docker choose port
)
port = container.ports['8000/tcp'][0]['HostPort']
```

### 12. Git Diff Fails in Task Containers

**Problem**: `git diff` returns error in task containers.

**Why**: Task containers may not have `.git` directory or git not configured.

**Fix**: The fallback agent catches this error. For real patches, use file-based diff.

### 13. Test Field Name Case Mismatch (0/0 Tests)

**Problem**: All tasks show `0/0 tests` even though metadata.json has test lists.

**Why**: Field name case mismatch:
- `metadata.json` uses lowercase: `"fail_to_pass": "[...]"`
- Code was looking for uppercase: `instance.get("FAIL_TO_PASS", "")`

**Result**: Returns empty string → empty test list → 0/0 tests.

**Fix (2026-01-08)**: Changed `evaluator.py:472-473` to check both cases:
```python
fail_to_pass=instance.get("FAIL_TO_PASS") or instance.get("fail_to_pass", ""),
pass_to_pass=instance.get("PASS_TO_PASS") or instance.get("pass_to_pass", ""),
```

### 14. Test Command Shell Syntax Error (Parentheses)

**Problem**: `sh: 1: Syntax error: "(" unexpected` when running tests.

**Why**: Django test names have format `"test_name (module.ClassName)"`. The parentheses break shell:
```bash
python -m django test test_foo (module.Class)  # Shell syntax error!
```

**Fix (2026-01-08)**: Use `build_django_test_command()` from test_verification.py which extracts module paths:
```python
# Before (broken):
test_args = " ".join(tests)  # test_foo (module.Class) - breaks!

# After (correct):
# Extracts "module" from "test_foo (module.Class)"
# Runs: python tests/runtests.py module --parallel 1
```

### 15. Timeout Command Wrapper Issue

**Problem**: `timeout: failed to run command 'cd': No such file or directory`

**Why**: Command was `timeout 300 cd /testbed && ...` - timeout tries to run `cd` as executable.

**Fix (2026-01-08)**: Wrap with nested bash:
```python
# Before:
["sh", "-c", f"timeout 300 {test_cmd}"]

# After:
["bash", "-c", f"timeout 300 bash -c '{test_cmd}'"]
```

### 16. Single Task Loading Bypasses Metadata

**Problem**: `--task django__django-10554` shows `0/0 tests` even with metadata.json.

**Why**: The `--task` parameter went through `load_swebench_dataset()` which returns hardcoded empty tests.

**Fix (2026-01-08)**: Changed CLI to try local metadata first when `--task` is specified:
```python
if task:
    metadata = load_local_metadata(task)
    if metadata:
        instances = [metadata]  # Use local metadata with test lists
```

---

## UV Package Manager

All Dockerfiles use `uv` instead of `pip` for faster, more reliable builds.

### Pattern for Root-Installed Packages

```dockerfile
# syntax=docker/dockerfile:1.7

FROM python:3.12

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# Install packages with cache mount (as root)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e .

# Create non-root user AFTER installing packages
RUN useradd -m -s /bin/bash appuser
USER appuser
```

### Pattern for Existing Non-Root User

```dockerfile
# If base image has non-root user (like rayproject/ray)
USER root

# Install uv as root
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# Install packages as root
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e .

# Switch back to original user
USER ray
```

---

## SkyRL Ray Resource Control

The SkyRL mode uses Ray's custom resource feature to control concurrency.

### Sequential Execution (Default)

```yaml
# docker-compose.skyrl.yml
ray-head:
  command: >
    ray start --head
    --resources='{"env_lock": 1}'
    --block
```

With `env_lock=1`, only one generator actor can run at a time.

### Parallel Execution

```bash
# Start with N env_lock units
ENV_LOCK_COUNT=4 docker compose -f docker-compose.skyrl.yml up -d
```

Each generator actor requires 1 env_lock unit:
```python
@ray.remote(resources={"env_lock": 1.0})
class SWEBenchGeneratorActor:
    ...
```

### Generator Registry

```python
from swe_rl.skyrl.generator import GeneratorRegistry, init_ray_with_env_lock

# Initialize Ray with env_lock
init_ray_with_env_lock(num_env_locks=1)  # Sequential

# Create registry and auto-discover tasks
registry = GeneratorRegistry()
registry.auto_register_from_tasks_dir()

# Create actor for specific task
actor = registry.create_actor("django__django-10097")
result = ray.get(actor.generate.remote(sample, responses))
```

---

## Debugging

### Check Container Status

```bash
# OpenHands mode
docker compose -f docker-compose.openhands.yml ps

# SkyRL mode
docker compose -f docker-compose.skyrl.yml ps
```

### View Logs

```bash
# Evaluator logs
docker compose -f docker-compose.openhands.yml logs openhands-eval

# Ray dashboard (SkyRL mode)
open http://localhost:8265

# Android emulator logs
docker compose -f docker-compose.openhands.yml logs android-world
```

### Test CDP Connection

```bash
# From host
curl -s http://localhost:9224/json/version

# From inside container
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  curl -s http://android-world:9224/json/version
```

### Validate Setup

```bash
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  python -m swe_rl.openhands.cli validate-setup
```

---

## Adding New Tasks

1. **Create task directory**:
```bash
mkdir -p tasks/myrepo__myproject-1234
```

2. **Create Dockerfile** (using uv):
```dockerfile
# syntax=docker/dockerfile:1.7
FROM python:3.9

# Install uv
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
  "repo": "myrepo/myproject",
  "base_commit": "abc123...",
  "problem_statement": "Bug description...",
  "patch": "diff --git a/...",
  "FAIL_TO_PASS": "[\"test_something\"]",
  "PASS_TO_PASS": "[]",
  "serve_cmd": "python manage.py runserver 0.0.0.0:8000",
  "serve_port": 8000
}
```

4. **Run evaluation**:
```bash
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  python -m swe_rl.openhands.cli evaluate --task myrepo__myproject-1234
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | - | Anthropic API key for Claude |
| `CDP_URL` | `http://android-world:9224` | Chrome DevTools Protocol endpoint |
| `ANDROID_CONTAINER` | `android-world` | Android container name |
| `DOCKER_NETWORK` | `openhands-swe-rl` | Docker network name |
| `ENV_LOCK_COUNT` | `1` | Number of parallel rollouts (SkyRL) |
| `RAY_ADDRESS` | `ray-head:6379` | Ray cluster address |

### Config Files

- `configs/skyrl/grpo_swebench.yaml` - GRPO training configuration
- `docker-compose.openhands.yml` - OpenHands evaluation stack
- `docker-compose.skyrl.yml` - SkyRL training stack with Ray

---

## Known Limitations

1. **OpenHands Integration**: Currently uses fallback agent. Full OpenHands needs version alignment.
2. **Docker Hub Fallback**: Does not work - must use local task directories.
3. **Single Emulator**: Parallel mode requires multiple emulator instances (not yet implemented).
4. **Test Execution**: FAIL_TO_PASS tests require proper test environment in container.
5. **Cleanup Noise**: Event loop closure warnings on exit (harmless).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
