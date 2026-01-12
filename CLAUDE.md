# SkyRL Project Preferences

## CRITICAL: PURE DOCKER-BASED EXECUTION IS MANDATORY

**This is the most important rule in this project. Everything MUST run in Docker containers.**

This is an absolute, non-negotiable requirement:
- **NEVER** run `python`, `swe-rl`, or any code directly on the host machine
- **NEVER** run tests, evaluations, or scripts on the host
- **ALWAYS** use `docker compose run` or the provided shell scripts
- **ALWAYS** verify you are inside a container before running any code

### Why This Is Critical

1. **Reproducibility**: The host environment is unpredictable and varies between machines
2. **Isolation**: Host dependencies pollute results and cause hard-to-debug failures
3. **Portability**: Docker ensures identical behavior across all environments
4. **CI/CD Ready**: Pure Docker flow can run in any CI system without modification
5. **Trust**: Results from non-Docker runs cannot be trusted or compared

### The Only Valid Ways to Run Code

```bash
# CORRECT - Use the run script (STRONGLY PREFERRED)
./scripts/run_all_tasks.sh
./scripts/run_all_tasks.sh --task django__django-10914
./scripts/run_all_tasks.sh --limit 5

# CORRECT - Use docker compose directly
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
  swe-rl execute --task django__django-10914

# CORRECT - Interactive shell in container
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker bash
```

### NEVER DO THIS

```bash
# WRONG - Running on host (ABSOLUTELY FORBIDDEN)
python -m swe_rl.openhands.cli execute --task django__django-10914
swe-rl execute --task django__django-10914
python scripts/eval_skyrl.py --num-instances 1
pytest tests/

# WRONG - Even "quick tests" on host are forbidden
python -c "from swe_rl.tasks.executor import TaskExecutor; ..."
```

### How to Verify You're in Docker

Before running any code, check:
```bash
# Inside container: this file exists
cat /.dockerenv

# Inside container: hostname is container ID
hostname
```

---

## CRITICAL: Rebuild Container After Code Changes

**After modifying ANY code in `swe_rl/`, you MUST rebuild the container before testing.**

```bash
# ALWAYS run this after code changes:
docker compose -f docker-compose.ray.yml --profile standalone build ray-worker

# Then run:
./scripts/run_all_tasks.sh --task django__django-10914
```

**Past Mistake (2026-01-05):** Code changes were made but tests were run without rebuilding. The old code was still running inside the container, making test results meaningless. This wastes time and creates false impressions about what was tested.

**Why this happens:**
- The container uses `pip install -e .` during build
- Source code is copied INTO the container at build time
- Host code changes are NOT reflected in running containers
- You MUST explicitly rebuild to pick up changes

---

## CRITICAL: Restart Emulator Between Tasks

**The Android emulator MUST be restarted between every task.**

This is mandatory, no exceptions:
- Do NOT try to optimize by keeping the emulator running
- Do NOT try to clean up browser state programmatically
- ALWAYS restart the entire android-world container

**Why:**
- WootzApp accumulates browser state (tabs, memory, cached resources)
- Heavy pages leave the browser sluggish
- CDP connections become stale, causing timeouts
- Fresh emulator = clean, reproducible results
- Debugging state issues costs MORE time than restarting

The `run_all_tasks.sh` script handles this automatically.

---

## CRITICAL: Docker Cleanup to Prevent WSL2 Crashes

**Docker images accumulate and can fill your disk, causing WSL2 to crash and become unbootable.**

### Root Cause (2026-01-12)
WSL2 crashed 4 times because Docker accumulated 428GB of images, filling the Windows C: drive. WSL2's virtual disk grows but doesn't auto-shrink.

### After Every Development Session

```bash
# Remove dangling resources
docker system prune -f
docker volume prune -f
```

### Weekly Maintenance

```bash
# Remove ALL unused images (aggressive)
docker system prune -af --volumes
docker builder prune -af

# Check disk usage (should be < 50GB)
docker system df
```

### If WSL2 Crashes or Won't Boot

From Windows PowerShell (as Administrator):
```powershell
wsl --shutdown
Optimize-VHD -Path "$env:LOCALAPPDATA\Packages\CanonicalGroupLimited.Ubuntu*\LocalState\ext4.vhdx" -Mode Full
```

Or via diskpart:
```cmd
wsl --shutdown
diskpart
select vdisk file="C:\Users\<USERNAME>\AppData\Local\Packages\CanonicalGroupLimited.Ubuntu22.04onWindows_*\LocalState\ext4.vhdx"
compact vdisk
exit
```

### Monitoring

```bash
# Check Windows disk from WSL
df -h /mnt/c

# Check Docker disk usage
docker system df
```

---

## CRITICAL: Git Push Restrictions

**NEVER run `git push` under any circumstances.**

- Do NOT push code to any remote repository
- Do NOT push to origin, upstream, or any other remote
- The user will handle all pushes manually

---

## CRITICAL: No Fake/Placeholder Values

**NEVER use hardcoded or placeholder reward values.**

- Do NOT use `visual_reward = 0.5  # Placeholder`
- Do NOT create scripts that bypass the real RL flow
- All rewards MUST come from real ChromiumRL signals
- If something fails, report honestly - do NOT fake success

---

## CRITICAL: Gemini Only - No Other LLM Permitted

**This project MUST use Google Gemini via Vertex AI. No other LLM is permitted.**

This is an absolute, non-negotiable requirement:
- **ONLY** use Gemini models (gemini-2.0-flash, gemini-2.5-pro, etc.)
- **NEVER** use Claude, GPT-4, or any other LLM
- **NEVER** fall back to Anthropic API
- **FAIL IMMEDIATELY** if Gemini/Vertex AI is not configured

### Required Configuration

The service account JSON MUST be present at:
```
secrets/gcp-service-account.json
```

Environment variable (set in docker-compose):
```
GOOGLE_APPLICATION_CREDENTIALS=/home/ray/app/secrets/gcp-service-account.json
```

### Default Model

```python
model = "gemini-2.0-flash"  # Fast, cost-effective
# or
model = "gemini-2.5-pro"    # Higher quality
```

### Why Gemini Only

1. **Cost**: Gemini via Vertex AI is significantly cheaper
2. **Consistency**: Single LLM ensures reproducible results
3. **Integration**: Already integrated with GCP infrastructure
4. **No API Keys**: Uses service account, not API keys

### Verification

Before any LLM call, verify:
```python
import os
creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
if not creds or not Path(creds).exists():
    raise RuntimeError("FATAL: Gemini credentials not found. Cannot proceed.")
```

---

## Architecture

```
Host Machine
└── ./scripts/run_all_tasks.sh (ONLY entry point)
    └── docker compose -f docker-compose.ray.yml --profile standalone
        ├── ray-worker container   # Runs CLI, spawns task containers
        ├── android-world          # Emulator + WootzApp + CDP
        └── task containers        # Per-task servers (sibling containers)
```

### Docker Socket Access

The ray-worker container spawns sibling task containers via Docker socket:
```yaml
volumes:
  - /var/run/docker.sock:/var/run/docker.sock
group_add:
  - "118"  # Docker socket GID
environment:
  - DOCKER_BUILDKIT=1
```

---

## Browser Selection

**ALWAYS use WootzApp as the preferred browser.**

- Default browser: `wootzapp` (NOT chrome)
- Package: `com.wootzapp.web`
- APK location: `android_world/docker_setup/apks/WootzApp-x86_64.apk`

### WootzApp Gotcha: Command Line File Path

WootzApp reads flags from Chrome's path (not its own):
```bash
# CORRECT
/data/local/tmp/chrome-command-line

# WRONG (ignored)
/data/local/tmp/wootzapp-command-line
```

---

## Entry Points

```bash
# Run all tasks (RECOMMENDED)
./scripts/run_all_tasks.sh

# Run single task
./scripts/run_all_tasks.sh --task django__django-10914

# Via docker compose
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
  swe-rl execute --task django__django-10914

# Interactive debugging
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker bash
```

---

## Verification Commands

```bash
# Check CDP connection
curl http://localhost:9224/json/version

# Check container status
docker compose -f docker-compose.ray.yml --profile standalone ps

# View logs
docker compose -f docker-compose.ray.yml logs ray-worker
docker compose -f docker-compose.ray.yml logs android-world
```
