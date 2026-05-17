# W8-RL Project Preferences

## Current Runtime Names

Production commands should use the current compose services:

- `griddly-ray-head`
- `griddly-ray-worker`
- `griddly-ray-worker-tinker`
- `griddly-android-world`
- `griddly-clip-server`

Use `README.md` as the command source of truth for build, emulator, snapshot,
eval, and training flow.

## CRITICAL: PURE DOCKER-BASED EXECUTION IS MANDATORY

**This is the most important rule in this project. Everything MUST run in Docker containers.**

This is an absolute, non-negotiable requirement:
- **NEVER** run `python`, `w8-rl`, or any code directly on the host machine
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
docker compose -f docker-compose.ray.yml --profile standalone run griddly-ray-worker \
  w8-rl execute --task django__django-10914

# CORRECT - Interactive shell in container
docker compose -f docker-compose.ray.yml --profile standalone run griddly-ray-worker bash
```

### NEVER DO THIS

```bash
# WRONG - Running on host (ABSOLUTELY FORBIDDEN)
python -m w8_rl.openhands.cli execute --task django__django-10914
w8-rl execute --task django__django-10914
python scripts/train_tinker.py --task-dir tasks --num-steps 1
pytest tests/

# WRONG - Even "quick tests" on host are forbidden
python -c "from w8_rl.tasks.executor import TaskExecutor; ..."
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

**After modifying ANY code in `w8_rl/`, you MUST rebuild ALL containers before testing.**

```bash
# MANDATORY - Run this after ANY code changes:
docker compose -f docker-compose.ray.yml --profile standalone build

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

## CRITICAL: Validate Docker Image Freshness Before Any Run

**Before ANY trial run, debug session, or test execution, you MUST verify the Docker image contains the latest code.**

This is a mandatory validation step:
1. **ALWAYS** run `docker compose -f docker-compose.ray.yml --profile standalone build` before debugging
2. **NEVER** assume the existing image is up-to-date
3. **NEVER** skip the build step to "save time"

### Verification Checklist (Before Every Docker Run)

```bash
# Step 1: ALWAYS rebuild (even if you think nothing changed)
docker compose -f docker-compose.ray.yml --profile standalone build

# Step 2: Verify the build completed successfully (exit code 0)
echo $?  # Must be 0

# Step 3: Now you may run tests/debug
docker compose -f docker-compose.ray.yml --profile standalone run griddly-ray-worker ...
```

### Why This Validation Is Mandatory

1. **Silent failures**: Running stale code produces misleading results with no warning
2. **Wasted debugging**: You may spend hours debugging code that isn't even running
3. **False confidence**: Tests may pass/fail based on old code, not your changes
4. **Untraceable bugs**: Issues may appear fixed or broken due to stale state

**Rule:** If you haven't run `build` in the current session, assume the image is stale

---

## CRITICAL: Always Rebuild the FULL Stack - Never Individual Containers

**NEVER rebuild individual containers. ALWAYS rebuild the entire stack.**

```bash
# CORRECT - Rebuild the FULL stack:
docker compose -f docker-compose.ray.yml --profile standalone build

# WRONG - Never rebuild individual containers:
docker compose -f docker-compose.ray.yml --profile standalone build griddly-ray-worker
docker compose -f docker-compose.ray.yml build griddly-ray-head
docker build -t rollout-ray-worker .
```

### Why Individual Rebuilds Are Forbidden

1. **Dependency drift**: Containers share code and dependencies; rebuilding one leaves others stale
2. **Inconsistent state**: griddly-ray-worker, griddly-ray-head, nodemanager all share `w8_rl/` code
3. **Silent breakage**: An individually rebuilt container may work, but break when interacting with stale siblings
4. **False confidence**: Tests may pass in one container while others have old code

### The Only Valid Build Command

```bash
docker compose -f docker-compose.ray.yml --profile standalone build
```

This rebuilds ALL containers in the stack:
- `griddly-ray-worker`
- `griddly-ray-worker-0`
- `griddly-ray-head`
- `griddly-android-world`
- `android-sidecar-0`
- `nodemanager`

### If Build Fails

If the full stack build fails, you MUST fix the issue before proceeding:

1. **Read the error message carefully** - identify which container/step failed
2. **Fix the root cause** - don't try to work around by building individual containers
3. **Re-run the full build** - verify ALL containers build successfully
4. **Never proceed with partial builds** - a partial build is worse than no build

```bash
# If build fails, fix the issue and retry:
docker compose -f docker-compose.ray.yml --profile standalone build

# Verify exit code is 0:
echo $?  # Must be 0 before proceeding
```

---

## CRITICAL: Use Timeouts on All Long-Running Commands

**NEVER run Docker builds or training commands without explicit timeouts.**

```bash
# CORRECT - Always use timeout:
timeout 300 docker compose -f docker-compose.ray.yml build griddly-ray-worker 2>&1

# CORRECT - For training, use timeout with tee to capture logs:
timeout 600 ./scripts/train.sh @swebench --num-steps 2 2>&1 | tee /tmp/training.log

# WRONG - No timeout, can hang indefinitely:
docker compose -f docker-compose.ray.yml build griddly-ray-worker
./scripts/train.sh @swebench --num-steps 10
```

**Rule:** If a build/command runs longer than 5 minutes without visible progress, STOP and diagnose.

---

## CRITICAL: When Full Build Hangs, Use Incremental Patch

**If `docker compose build` hangs on model downloads or network issues, use a patch Dockerfile.**

The full build re-downloads CLIP models, tokenizers, and dependencies. If it hangs, don't wait - patch the code layer on top of the existing image:

```bash
# Create a patch Dockerfile:
cat > /tmp/Dockerfile.patch << 'EOF'
FROM rollout-ray-worker:latest
COPY w8_rl/ /home/ray/app/w8_rl/
EOF

# Build in seconds (not minutes):
timeout 60 docker build -f /tmp/Dockerfile.patch -t rollout-ray-worker:latest .
```

**When to use this:**
- Full build stuck on step "Downloading CLIP model"
- Full build stuck on "Downloading Qwen tokenizer"
- Network issues causing pip/uv to timeout
- Any build that hasn't progressed in 2+ minutes

**Past Mistake (2026-02-02):** Waited 45+ minutes for builds that were stuck on CLIP download, when a 6-second patch build would have worked.

---

## CRITICAL: CDP/ChromiumRL is MANDATORY - Never Skip It

**CDP/ChromiumRL is our core product. NEVER suggest skipping it for any task type.**

This is an absolute, non-negotiable requirement:
- **NEVER** add `SKIP_CDP` or similar bypass flags
- **NEVER** suggest that SWE-bench "doesn't need browser"
- **NEVER** create code paths that skip CDP connection
- **ALL** tasks (SWE-bench, Design2Code, etc.) MUST use CDP/ChromiumRL

### Why This Is Critical

1. **Business Model**: We sell CDP-based rewards. Without CDP, we have no product.
2. **Consistency**: All tasks must go through the same CDP/ChromiumRL pipeline
3. **Value Proposition**: Browser-based RL is what differentiates our approach
4. **Data Quality**: Rewards from CDP are the ground truth

### NEVER DO THIS

```python
# WRONG - NEVER skip CDP for any task type
if task_type == "swe-bench":
    skip_cdp = True  # ABSOLUTELY FORBIDDEN

# WRONG - NEVER add bypass flags
SKIP_CDP = os.environ.get("SKIP_CDP")  # ABSOLUTELY FORBIDDEN

# WRONG - NEVER suggest CDP is optional
# "SWE-bench doesn't need browser"  # THIS IS A LIE
```

### Correct Approach

ALL tasks must:
1. Connect to CDP via `_connect_cdp()`
2. Use ChromiumRL for reward signals
3. Capture screenshots for observation
4. Run through the full browser-based pipeline

**Past Mistake (2026-02-02):** Suggested adding `SKIP_CDP=1` for SWE-bench training, claiming "we don't need browser." This undermines our core business.

---

## CRITICAL: Pre-baked Assets Stay Baked - Never Re-download

**The Docker image already contains baked-in models. NEVER trigger re-downloads.**

These are PRE-BAKED in the image (do NOT re-download):
- CLIP model (ViT-B-32 openai) - baked in Dockerfile step 16
- Qwen tokenizer - baked in Dockerfile step 15
- PyTorch CPU - baked in Dockerfile step 13
- All pip dependencies - baked in Dockerfile step 12

**If you see these downloading at runtime, something is WRONG:**
```
# BAD - These should NOT appear in logs:
"Downloading CLIP model..."
"Downloading Qwen tokenizer..."
```

**Fix:** Use the patch Dockerfile approach instead of `--no-cache` full rebuilds.

---

## CRITICAL: Monitor Build Progress - Diagnose Immediately

**Check logs every 30 seconds during builds. Diagnose stuck builds immediately.**

```bash
# Watch build progress:
tail -f /tmp/build.log

# Check if output is growing:
wc -l /tmp/build.log  # Run twice, 30s apart - if same, build is stuck

# Check which step is stuck:
grep -E "^#[0-9]+" /tmp/build.log | tail -5
```

**Signs of a stuck build:**
- Same log line count after 30 seconds
- No new output for 2+ minutes
- Stuck on "Downloading..." without progress percentage

**Action when stuck:** STOP immediately and use patch Dockerfile.

---

## CRITICAL: Restart Emulator Between Tasks

**The Android emulator MUST be restarted between every task.**

This is mandatory, no exceptions:
- Do NOT try to optimize by keeping the emulator running
- Do NOT try to clean up browser state programmatically
- ALWAYS restart the entire griddly-android-world container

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

## CRITICAL: Never Run Tests/Builds in Background

**NEVER use `run_in_background=true` for commands where you need the results.**

This is a strict rule:
- **NEVER** run `pytest` in background
- **NEVER** run `docker compose build` in background
- **NEVER** run any command in background if you need to verify its output
- **ONLY** use background for long-running services (dev servers, watchers)

### Why This Is Critical

1. **Lost tracking**: Background tasks survive context compaction but you lose their task IDs
2. **No verification**: You can't verify tests passed if you don't wait for results
3. **Orphaned processes**: Background tasks keep running with no way to check on them
4. **User frustration**: Creates zombie processes the user has to clean up

### The Rule

```python
# WRONG - pytest in background (can't verify results, loses tracking)
Bash(command="pytest tests/", run_in_background=True)

# CORRECT - wait for pytest results
Bash(command="pytest tests/")

# ACCEPTABLE - dev server in background (meant to keep running)
Bash(command="npm run dev", run_in_background=True)
```

### If You Must Use Background

If you absolutely must use background (rare), IMMEDIATELY:
1. Record the task ID in TodoWrite
2. Check on it before doing other work
3. Clean it up when done

**Past Mistake (2026-01-16):** Ran pytest in background to "save time", then context was compacted, lost the task ID, and left an orphaned docker compose process running. User had to clean it up manually.

---

## CRITICAL: Git Push Restrictions

**NEVER run `git push` under any circumstances.**

- Do NOT push code to any remote repository
- Do NOT push to origin, upstream, or any other remote
- The user will handle all pushes manually

---

## CRITICAL: Stand By Approved Plans - Don't Backtrack Without Evidence

**When you have approved and started implementing a plan, DO NOT backtrack when questioned unless you can prove the plan is wrong with concrete evidence.**

This is a strict rule:
- **NEVER** immediately assume a plan is wrong when the user questions it
- **ALWAYS** investigate why current behavior differs from intended behavior
- **CHECK** if there's a workaround masking the bug (code working around missing functionality)
- **VERIFY** with evidence before claiming a fix is "unnecessary"

### Why This Matters

1. **Plans are approved for a reason** - You analyzed the code and identified the issue
2. **Workarounds mask bugs** - "It's working" may mean slower/wrong workaround is in use
3. **Backtracking wastes time** - Implementing, backtracking, then re-implementing is inefficient
4. **User trust** - Flip-flopping undermines confidence in your analysis

### The Correct Response to Questions

When the user questions a planned fix:

```
# WRONG - Immediate capitulation
User: "If X wasn't working, how was Y running?"
Assistant: "You're right, Fix X may be unnecessary..."

# CORRECT - Investigate the discrepancy
User: "If X wasn't working, how was Y running?"
Assistant: "Good question. Let me investigate...
- The intended behavior uses X
- Current code has workaround Z that avoids X
- This workaround is slower/suboptimal
- Fix X enables the intended faster path"
```

### Past Mistake (2026-01-19)

Plan identified: ADB not installed in griddly-ray-worker, but `env_reset.py` needs it for userspace reboot.
User questioned: "If ADB wasn't there, how was SWE-bench running?"
**WRONG response:** "Fix 4 may be unnecessary"
**Actual situation:** `run_all_tasks.sh` was using slow container restarts as workaround. ADB enables the intended faster userspace reboot.

**The plan was correct. The backtracking was wrong.**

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
        ├── griddly-ray-worker container   # Runs CLI, spawns task containers
        ├── griddly-android-world          # Emulator + WootzApp + CDP
        └── task containers        # Per-task servers (sibling containers)
```

### Docker Socket Access

The griddly-ray-worker container spawns sibling task containers via Docker socket:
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

## CRITICAL: Ray Head is Required

**A Ray head node is REQUIRED for all execution. Running only griddly-ray-worker is NOT supported.**

This is mandatory for:
- Distributed Ray cluster functionality
- Ray dashboard visibility at http://localhost:8265
- Ray metrics (w8rl_cdp_connected, w8rl_cdp_disconnects)

The `run_all_tasks.sh` script automatically:
1. Builds the full Docker stack
2. Starts the Ray head node
3. Connects workers to the head via RAY_ADDRESS

**If Ray head is not running, execution will fail fast.**

---

## CRITICAL: Use train.sh for Training - Never Bypass It

**Training must ALWAYS go through scripts/train.sh.**

This is mandatory for distributed architecture:
- **NEVER** run training directly on griddly-ray-head
- **NEVER** use `docker exec griddly-ray-head python ... train_tinker.py`
- **ALWAYS** use `./scripts/train.sh @swebench ...`

### Why This Matters

1. **griddly-ray-head is the coordinator** - not a worker node
2. **train.sh sets correct RAY_ADDRESS** - uses `ray://griddly-ray-head:10001` (Ray client protocol)
3. **Running on griddly-ray-head defeats the purpose** - breaks distributed scaling
4. **Standalone workers need ray:// protocol** - GCS address only works for cluster-joined containers

### Ray Address Protocols

```bash
# For standalone workers (docker compose run griddly-ray-worker)
RAY_ADDRESS=ray://griddly-ray-head:10001   # Ray client protocol - CORRECT

# For cluster workers (ray start --address=griddly-ray-head:6379)
RAY_ADDRESS=griddly-ray-head:6379          # GCS address - only for joined nodes
```

### The Difference

- **GCS address (griddly-ray-head:6379)**: Requires the container to either:
  1. Have run `ray start --address=...` to join the cluster, OR
  2. Share /tmp/ray session directory with griddly-ray-head
- **Ray client protocol (ray://griddly-ray-head:10001)**: Allows external containers to connect without joining

### Past Mistake (2026-02-02)

Training failed with:
```
ValueError: Can't find a `node_ip_address.json` file from /tmp/ray/session_*
```

Root cause: `docker compose run griddly-ray-worker` creates a NEW container that doesn't meet GCS requirements. The fix is to use `ray://` protocol for standalone workers.

---

## Entry Points

```bash
# Run all tasks (RECOMMENDED - automatically starts Ray head)
./scripts/run_all_tasks.sh

# Run single task (automatically starts Ray head)
./scripts/run_all_tasks.sh --task django__django-10914

# Training (ALWAYS use train.sh)
./scripts/train.sh @swebench --policy stub --num-steps 1

# Manual Ray startup (for debugging or running individual commands)
docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-ray-head
docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-android-world

# Then run commands (RAY_ADDRESS is already set correctly in docker-compose.ray.yml)
docker compose -f docker-compose.ray.yml --profile standalone run \
  griddly-ray-worker \
  w8-rl execute --task django__django-10914

# Interactive debugging (with Ray connection)
docker compose -f docker-compose.ray.yml --profile standalone run \
  griddly-ray-worker bash
```

---

## Verification Commands

```bash
# Check Ray dashboard (REQUIRES griddly-ray-head running)
curl http://localhost:8265/api/version

# Check CDP connection
curl http://localhost:9224/json/version

# Check container status
docker compose -f docker-compose.ray.yml --profile standalone ps

# View logs
docker compose -f docker-compose.ray.yml logs griddly-ray-head
docker compose -f docker-compose.ray.yml logs griddly-ray-worker
docker compose -f docker-compose.ray.yml logs griddly-android-world
```

---

## Development Tools

### Ripgrep (rg) is Available

**Use `rg` instead of `grep` for faster, more powerful searches.**

```bash
# Search for pattern in all Python files
rg "SWE_RL_" --type py

# Search with context (3 lines before/after)
rg -C3 "TASKS_DIR" --type py

# Search in specific directory
rg "docker_network" w8_rl/

# List files containing pattern (like grep -l)
rg -l "SWE_RL_" --type py

# Case-insensitive search
rg -i "swe-rl"

# Search multiple file types
rg "TASKS_DIR" --type py --type yaml

# Exclude directories
rg "import" --type py --glob '!tests/*'

# Show only filenames and count
rg -c "def test_" --type py
```

**Why ripgrep over grep:**
1. **Faster** - 10-100x faster on large codebases
2. **Smart defaults** - Respects .gitignore, skips binary files
3. **Better regex** - Full Rust regex support
4. **Colored output** - Easier to read results

### After Bulk Renames

When renaming project identifiers (like `swe-rl` → `w8-rl`), search for ALL variations:

```bash
# Search for all naming variations
rg "swe.rl|swe_rl|SWE.RL|SWE_RL" --type py --type yaml --type toml
rg "swe-rl" --type sh --type md

# Verify no stale references remain
rg "SWE_RL_" --type py  # Should return nothing after rename
```
