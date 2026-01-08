# SkyRL: Multi-Signal Reward Training for Code Fixing Agents

**Training AI agents to fix bugs using visual, semantic, and browser performance signals.**

A research infrastructure for evaluating and training code-fixing agents on SWE-bench using multi-signal rewards collected from a real Android browser via Chrome DevTools Protocol (CDP).

---

## Quick Start

```bash
# 1. Prerequisites
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
cp /path/to/gcp-service-account.json secrets/

# 2. Run all tasks (pure Docker flow)
./scripts/run_all_tasks.sh

# 3. Run a single task
./scripts/run_all_tasks.sh --task django__django-10880

# 4. Check results
cat output/summary.json | python -m json.tool
```

**Note:** This project uses Google Gemini via Vertex AI. The GCP service account JSON is required.

---

## Architecture

**Everything runs in Docker containers. No code runs on the host.**

```
Host Machine
└── ./scripts/run_all_tasks.sh (ONLY entry point on host)
    └── docker compose -f docker-compose.ray.yml --profile standalone
        ├── ray-worker container    # Runs CLI, spawns task containers
        │   └── swe-rl execute      # Gemini agent + reward collection
        ├── android-world           # Emulator + WootzApp + CDP
        │   └── ChromiumRL          # Visual/semantic/performance signals
        └── task containers         # Per-task web servers (sibling containers)
            └── Django/Sphinx/etc   # Serve on port 8000
```

### Key Design Principles

1. **Pure Docker flow** - Everything runs in containers, nothing on host
2. **Gemini only** - Uses Google Gemini via Vertex AI (no other LLMs)
3. **Emulator restart between tasks** - Ensures clean browser state
4. **Self-contained task directories** - Each task has Dockerfile + metadata.json
5. **5 reward signals** - Visual, semantic, ChromiumRL, patch similarity, test

---

## Pre-Flight Checks

The `run_all_tasks.sh` script automatically verifies:

1. **Docker** - Daemon running and accessible
2. **Gemini credentials** - `secrets/gcp-service-account.json` exists and valid
3. **Layer caching** - Dockerfile optimized for fast rebuilds

```bash
# Example output:
[INFO] Step 0: Pre-flight checks...
[INFO] Checking Docker...
[OK] Docker OK
[INFO] Checking Gemini credentials...
[OK] Gemini credentials OK (project: your-project-id)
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
INSTANCE: django__django-10880 | Attempt 1 | Temperature: 0.0
================================================================================

REWARD BREAKDOWN:
-----------------
[OK] Visual (SSIM):           0.9980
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
      passed:                1/1
      is_resolved:           TRUE

COMBINED REWARD:             0.6798
STATUS:                      ALL REWARDS GENERATED OK
================================================================================
```

---

## Latest Test Results (January 2026)

| Task | Status | Visual | Semantic | ChromiumRL | Combined |
|------|--------|--------|----------|------------|----------|
| django__django-10880 | PASSED (resolved) | 0.9980 | 1.0000 | 0.2000 | 0.6798 |

**All 5 reward signals collecting at 100% success rate.**

Model: `gemini-2.0-flash` via Vertex AI

---

## Directory Structure

```
SkyRL/
├── docker-compose.ray.yml       # Main compose file
├── Dockerfile.ray-worker        # Ray worker with Docker-in-Docker
├── scripts/
│   └── run_all_tasks.sh         # Main entry point (with pre-flight checks)
│
├── swe_rl/
│   ├── openhands/               # CLI and evaluation
│   │   ├── cli.py               # swe-rl command
│   │   ├── agent.py             # Gemini-based agent
│   │   ├── evaluator.py         # Best-of-K orchestrator
│   │   └── reward_collector.py  # Multi-signal rewards
│   │
│   └── skyrl/                   # SkyRL/OpenEnv integration
│       └── env/                 # BaseTextEnv implementation
│           ├── base_text_env.py # OpenEnv interface
│           └── openenv_wrapper.py # SWEBenchOpenEnv
│
├── tasks/                       # Pre-built task directories
│   └── django__django-10880/
│       ├── Dockerfile
│       └── metadata.json
│
├── secrets/                     # GCP credentials (gitignored)
│   └── gcp-service-account.json
│
├── android_world/               # Android emulator
│   └── docker_setup/apks/       # WootzApp APK
│
└── output/                      # Results
    └── summary.json
```

---

## CLI Commands

All commands run inside Docker containers:

```bash
# Run via script (RECOMMENDED)
./scripts/run_all_tasks.sh --task django__django-10880
./scripts/run_all_tasks.sh --limit 5
./scripts/run_all_tasks.sh --force-rebuild  # Force full container rebuild

# Via docker compose
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
  swe-rl execute --task django__django-10880

# Interactive debugging
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker bash
```

---

## Configuration

### Required Files

| File | Description |
|------|-------------|
| `secrets/gcp-service-account.json` | GCP service account for Gemini API |
| `android_world/docker_setup/apks/WootzApp-x86_64.apk` | WootzApp browser APK |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_APPLICATION_CREDENTIALS` | `/home/ray/app/secrets/gcp-service-account.json` | GCP credentials path |
| `CDP_URL` | `http://android-world:9224` | Chrome DevTools Protocol endpoint |
| `DOCKER_NETWORK` | `ray-swe-rl` | Docker network name |
| `DOCKER_BUILDKIT` | `1` | Enable BuildKit for image builds |

---

## Known Gotchas

### 1. Gemini Credentials Required

The script will fail immediately if `secrets/gcp-service-account.json` is missing:
```
[ERROR] FATAL: Gemini credentials not found at secrets/gcp-service-account.json
```

### 2. Emulator Must Restart Between Tasks

The script handles this automatically. Never try to optimize by keeping emulator running.

### 3. Docker Socket Permissions

The ray-worker needs access to Docker socket:
```yaml
group_add:
  - "118"  # Docker socket GID on host
```

### 4. Layer Caching

The Dockerfile is optimized so script changes don't trigger pip reinstalls:
- `swe_rl/` changes rebuild pip install layer
- `scripts/` and `configs/` changes only rebuild final layers

---

## License

MIT License. See [LICENSE](LICENSE) for details.
