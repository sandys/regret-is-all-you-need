# SWE-RL: OpenHands Evaluation with Multi-Signal Rewards

**Training AI agents to fix bugs using visual, semantic, and browser performance signals.**

A research infrastructure for evaluating code-fixing agents on SWE-bench using multi-signal rewards collected from a real Android browser via Chrome DevTools Protocol (CDP).

---

## TL;DR - Run an Evaluation

```bash
# 1. Place required files
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
cp /path/to/gcp-service-account.json secrets/
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env  # For Claude-powered agents

# 2. Run evaluation (uses local task directories)
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  python -m swe_rl.openhands.cli evaluate --limit 6 --best-of-k 1

# 3. Check results
cat output/summary.json | python -m json.tool
```

---

## Latest Run Results (January 2026)

Running 6 tasks with full 5-signal reward collection:

```
================================================================================
                         EVALUATION SUMMARY
================================================================================
Total Instances:        6
Total Attempts:         6

REWARD GENERATION HEALTH:
-------------------------
Visual (SSIM):          6/6 generated (100%)  ✓
Semantic:               6/6 generated (100%)  ✓
ChromiumRL:             6/6 generated (100%)  ✓
Patch Similarity:       6/6 generated (100%)  ✓
Test (is_resolved):     6/6 generated (100%)  ✓

OVERALL:                6/6 fully valid (100%) ✓
FAILED ATTEMPTS:        0

AVERAGE REWARDS:
--------------------------------------
Visual:                 0.9977
Semantic:               0.9917
ChromiumRL:             0.2000
Patch Similarity:       0.0000
Test Pass Rate:         0.0000
Combined:               0.2785

Duration:               558.9s (~9.3 min)
================================================================================
```

**Infrastructure fully validated** - all 5 reward signals collecting at 100% success rate.

---

## Architecture Overview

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

### Key Components

| Component | Location | Purpose |
|-----------|----------|---------|
| **OpenHands Evaluator** | `swe_rl/openhands/evaluator.py` | Orchestrates best-of-K evaluation |
| **OpenHands Agent** | `swe_rl/openhands/agent.py` | Runs OpenHands to produce patches |
| **Reward Collector** | `swe_rl/openhands/reward_collector.py` | Collects all 5 reward signals |
| **CLI** | `swe_rl/openhands/cli.py` | Command-line interface |
| **Task Directories** | `tasks/{instance_id}/` | Pre-built Dockerfiles for each task |

---

## Directory Structure

```
SWE-RL/
├── docker-compose.openhands.yml    # Main compose file for evaluation
├── Dockerfile.openhands            # Evaluator container image
│
├── swe_rl/
│   └── openhands/                  # OpenHands evaluation system
│       ├── agent.py                # OpenHands agent wrapper
│       ├── evaluator.py            # Best-of-K evaluation orchestrator
│       ├── reward_collector.py     # Multi-signal reward collection
│       ├── cli.py                  # Command-line interface
│       └── logging_config.py       # Detailed logging setup
│
├── tasks/                          # Pre-built task directories
│   ├── django__django-10097/       # Each task has:
│   │   ├── Dockerfile              #   - Container build instructions
│   │   ├── metadata.json           #   - Task configuration
│   │   └── patches/                #   - Gold patches (if available)
│   ├── django__django-10554/
│   ├── django__django-10880/
│   ├── django__django-10914/
│   ├── django__django-10973/
│   └── sphinx-doc__sphinx-9320/
│
├── android_world/                  # Android emulator infrastructure
│   ├── Dockerfile
│   └── docker_setup/
│       ├── apks/                   # WootzApp APK goes here
│       └── s6/                     # Service supervision
│
├── secrets/                        # Credentials (gitignored)
│   └── gcp-service-account.json
│
└── output/                         # Evaluation outputs
    ├── summary.json                # Overall results
    ├── summary.txt                 # Human-readable report
    └── instances/                  # Per-instance results
        └── {instance_id}/
            ├── result.json
            └── attempt_N/
                ├── agent_patch.diff
                └── rewards.json
```

---

## Prerequisites

- **Docker** and **Docker Compose** (v2.0+)
- **Linux with KVM support** (`/dev/kvm` for Android emulator)
- **8GB+ RAM** (Android emulator requires ~4GB)
- **WootzApp APK** (x86_64 build)
- **Anthropic API Key** (for Claude-powered OpenHands)

---

## Setup

### 1. Place Required Files

```bash
# WootzApp APK (required for ChromiumRL signals)
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/

# GCP credentials (for Vertex AI, optional)
mkdir -p secrets
cp /path/to/gcp-service-account.json secrets/

# Anthropic API key (for OpenHands agent)
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env
```

### 2. Build Containers

```bash
# Build the evaluation container
docker compose -f docker-compose.openhands.yml build openhands-eval
```

### 3. Run Evaluation

```bash
# Run with local task directories (default: --local-only)
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  python -m swe_rl.openhands.cli evaluate --limit 6 --best-of-k 1

# Run specific task
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  python -m swe_rl.openhands.cli evaluate --task django__django-10097 -k 3
```

---

## CLI Reference

```bash
# Evaluate tasks (uses local Dockerfiles by default)
python -m swe_rl.openhands.cli evaluate [OPTIONS]

Options:
  -d, --dataset TEXT      HuggingFace dataset (default: princeton-nlp/SWE-bench_Verified)
  -n, --limit INT         Maximum instances to evaluate (default: 10)
  -t, --task TEXT         Specific task ID to evaluate
  -k, --best-of-k INT     Attempts per instance (default: 5)
  -m, --model TEXT        LLM model (default: claude-sonnet-4-20250514)
  -o, --output TEXT       Output directory (default: output)
  -l, --local-only        Only run tasks with local Dockerfiles (default: True)

# Validate setup
python -m swe_rl.openhands.cli validate-setup

# Run single instance
python -m swe_rl.openhands.cli run-single django__django-10097 -k 1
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

### Combined Reward Formula

```python
combined = (
    0.10 * visual +                    # SSIM score
    0.28 * semantic.total +            # 6-dimension accessibility score
    0.14 * chromiumrl.total +          # 4-dimension browser signal score
    0.28 * patch_similarity +          # Code similarity to gold
    0.20 * test.pass_rate              # Test pass rate
)
```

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

**Why**: The container uses `pip install -e .` during build, copying source INTO the container.

**Fix**: ALWAYS rebuild after any code change:
```bash
docker compose -f docker-compose.openhands.yml build openhands-eval
```

**Past Mistake (2026-01-07)**: Fixed a bug (`self._docker_client` → `self.docker_client`) but ran tests without rebuilding. The old buggy code was still running in the container, wasting time debugging a "fixed" issue.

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
- Heavy pages leave browser sluggish
- CDP connections become stale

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

### 5. Chrome/WootzApp Command Line File Path

**Problem**: WootzApp ignores command-line flags.

**Why**: Despite being a separate browser, WootzApp reads flags from Chrome's path:
```
/data/local/tmp/chrome-command-line  # CORRECT
/data/local/tmp/wootzapp-command-line  # WRONG - ignored
```

**Fix**: Already handled in docker setup. If debugging manually:
```bash
echo '_ --enable-remote-debugging --remote-debugging-socket-name=wootzapp_world_devtools' \
  > /data/local/tmp/chrome-command-line
chmod 666 /data/local/tmp/chrome-command-line
```

### 6. CDP WebSocket Closes on Emulator Restart

**Problem**: `CDP WebSocket closed by server` errors during restart.

**Why**: Normal behavior - emulator restart closes all connections.

**Fix**: This is expected and handled gracefully. The code reconnects after restart.

### 7. Git Diff Fails in Task Containers

**Problem**: `git diff` returns error in task containers.

**Why**: Task containers may not have `.git` directory (depending on how Dockerfile was built).

**Fix**: The fallback agent catches this error and continues. For actual OpenHands integration, patches are collected differently.

### 8. Event Loop Already Closed on Exit

**Problem**: `RuntimeError: There is no current event loop in thread 'MainThread'` on cleanup.

**Why**: Async cleanup after event loop is closed.

**Impact**: None - evaluation completes successfully, this is just cleanup noise.

### 9. OpenHands Import Error

**Problem**: `cannot import name 'AppConfig' from 'openhands.core.config'`

**Why**: OpenHands package structure may have changed.

**Impact**: Falls back to simple agent. Full OpenHands integration needs version alignment.

### 10. Network Name Mismatch

**Problem**: `network swe-rl-net not found`

**Why**: Docker compose file uses `openhands-swe-rl` network, not `swe-rl-net`.

**Fix**: Read `DOCKER_NETWORK` from environment:
```python
docker_network = os.environ.get("DOCKER_NETWORK", "openhands-swe-rl")
```

---

## Key Code Locations

### Reward Collection (`swe_rl/openhands/reward_collector.py`)

```python
class RewardCollector:
    async def collect(self, instance_id, patch, gold_patch, ...) -> RewardBundle:
        # Step 1: Run FAIL_TO_PASS tests
        test_result = await self._run_tests(...)

        # Step 2: Compute patch similarity
        patch_similarity = compute_patch_similarity(gold_patch, patch)

        # Step 3: Restart emulator (CRITICAL)
        self._restart_android_emulator()

        # Step 4: Connect CDP and collect visual/semantic/chromiumrl
        async with CDPClient(self.cdp_url) as cdp:
            gold_signals = await self._capture_signals(cdp, gold_container)
            patched_signals = await self._capture_signals(cdp, patched_container)

            visual = compute_ssim(gold_signals.screenshot, patched_signals.screenshot)
            semantic = compute_semantic_reward(gold_signals.ax_tree, patched_signals.ax_tree)
            chromiumrl = compute_chromiumrl_reward(gold_signals, patched_signals)
```

### Local Task Loading (`swe_rl/openhands/cli.py:266-300`)

```python
def get_available_local_tasks() -> List[str]:
    """Get task IDs with local Dockerfiles."""
    tasks_dir = get_tasks_dir()
    return [d.name for d in tasks_dir.iterdir()
            if d.is_dir() and (d / "Dockerfile").exists()]

# In evaluate():
if local_only:
    available_tasks = get_available_local_tasks()
    instances = [load_metadata(task_id) for task_id in available_tasks[:limit]]
```

### Image Building (`swe_rl/openhands/reward_collector.py:740-785`)

```python
def _get_swebench_image(self, instance_id: str) -> str:
    """Build or get Docker image for a task."""
    task_dir = get_tasks_dir() / instance_id
    dockerfile_path = task_dir / "Dockerfile"

    if dockerfile_path.exists():
        local_image_name = f"swe-rl/{instance_id.lower()}:latest"

        # Check if already built
        try:
            self.docker_client.images.get(local_image_name)
            return local_image_name
        except docker.errors.ImageNotFound:
            pass

        # Build from local Dockerfile
        self.docker_client.images.build(
            path=str(task_dir),
            dockerfile="Dockerfile",
            tag=local_image_name,
        )
        return local_image_name

    # Fallback to Docker Hub (usually fails)
    return f"swebench/sweb.eval.x86_64.{instance_id.lower()}:latest"
```

---

## Debugging

### Check Container Status

```bash
docker compose -f docker-compose.openhands.yml ps
```

### View Logs

```bash
# Evaluator logs
docker compose -f docker-compose.openhands.yml logs openhands-eval

# Android emulator logs
docker compose -f docker-compose.openhands.yml logs android-world

# Detailed run logs
ls output/run_*/
cat output/run_*/evaluation.log
```

### Test CDP Connection

```bash
# From host
curl -s http://localhost:9224/json/version

# From inside container
docker compose -f docker-compose.openhands.yml run --rm openhands-eval \
  curl -s http://android-world:9224/json/version
```

### Manual Task Test

```bash
# Build task image
docker build -t test-task tasks/django__django-10097/

# Run task container
docker run -d --name test-task -p 8000:8000 --network openhands-swe-rl test-task

# Test server
curl http://localhost:8000/

# Cleanup
docker rm -f test-task
```

### Validate ChromiumRL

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

2. **Create Dockerfile**:
```dockerfile
FROM python:3.9

WORKDIR /testbed
RUN git clone https://github.com/myrepo/myproject.git .
RUN git checkout <base_commit>
RUN pip install -e .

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

### docker-compose.openhands.yml

```yaml
services:
  openhands-eval:
    build:
      dockerfile: Dockerfile.openhands
    environment:
      - CDP_URL=http://android-world:9224
      - ANDROID_CONTAINER=android-world
      - DOCKER_NETWORK=openhands-swe-rl
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock
      - ./tasks:/home/openhands/app/tasks
      - ./output:/home/openhands/app/output
    networks:
      - openhands-swe-rl

  android-world:
    build: ./android_world
    environment:
      - BROWSER=wootzapp
    shm_size: 2gb
    networks:
      - openhands-swe-rl
```

---

## Known Limitations

1. **OpenHands Integration**: Currently uses fallback agent. Full OpenHands needs version alignment.
2. **Docker Hub Fallback**: Does not work - must use local task directories.
3. **Test Execution**: FAIL_TO_PASS tests require proper test environment in container.
4. **Cleanup Noise**: Event loop closure warnings on exit (harmless).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
