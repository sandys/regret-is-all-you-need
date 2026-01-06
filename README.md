# SWE-RL: Visual Reinforcement Learning for Code Fixing

**Training AI agents to fix what they SEE, not just what tests say.**

A research infrastructure for training reinforcement learning agents on real-world frontend bugs using screenshot-based reward signals. SWE-RL enables AI systems to learn from visual feedback—fixing bugs that *look wrong*, not just bugs that fail tests.

---

## TL;DR - "Run SWE-RL"

```bash
# 1. Place required files
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
cp /path/to/gcp-service-account.json secrets/

# 2. Run everything
./run build 5   # Create 5 task directories
./run 5         # Run them
```

That's it. The `./run` script handles:
- Pre-flight checks (Docker, KVM, APK, credentials)
- Building and starting the Android emulator
- Waiting for healthy status
- Validating CDP connectivity and ChromiumRL domain
- Running all 3 codegen tasks
- Displaying results

**Commands:**
```bash
# Two-phase workflow (RECOMMENDED)
./run build 10   # Phase 1: Create 10 task directories with Dockerfiles
./run 10         # Phase 2: Run the 10 tasks that have directories

# Other commands
./run start      # Start Android emulator stack only
./run stop       # Clean shutdown (removes orphan containers)
./run validate   # Check CDP/ChromiumRL connectivity
./run status     # Show container status
./run logs       # View android logs
```

See [Two-Phase Workflow](#two-phase-workflow-build-then-run) for the full task execution guide.

---

## Latest Run Results (January 2026)

Running 5 Django tasks from SWE-bench Verified with full multi-signal rewards including **patch similarity**:

| Task | Success | Steps | Reward | Patch Sim | Visual | Files Changed |
|------|---------|-------|--------|-----------|--------|---------------|
| `django__django-10097` | ❌ | 25 | 0.426 | 7.8% | 0.92 | validators.py |
| `django__django-10554` | ❌ | 13 | 0.412 | 0.8% | 0.92 | compiler.py (missed query.py) |
| `django__django-10880` | ❌ | 30 | 0.439 | 14.1% | 0.92 | aggregates.py |
| `django__django-10914` | ✅ | 23 | **0.730** | **95.0%** | 0.998 | global_settings.py |
| `django__django-10973` | ❌ | 30 | 0.730 | 94.9% | 0.998 | postgresql/client.py |

**Summary:**
- **Infrastructure Success Rate:** 100% (5/5)
- **Agent Success Rate:** 20% (1/5)
- **Best Performer:** `django__django-10914` - 95% patch similarity, perfect semantic score
- **Near Miss:** `django__django-10973` - 94.9% patch similarity but tests failed (postgres unavailable)

### Reward Breakdown by Category

| Category | Weight | Task 1 | Task 2 | Task 3 | Task 4 ✅ | Task 5 |
|----------|--------|--------|--------|--------|----------|--------|
| **Visual (SSIM)** | - | 0.917 | 0.917 | 0.917 | 0.998 | 0.998 |
| **Semantic Total** | - | 0.283 | 0.283 | 0.283 | 1.000 | 1.000 |
| **Patch Similarity** | - | 0.078 | 0.008 | 0.141 | **0.950** | **0.949** |
| **ChromiumRL Total** | - | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 |
| **Composite Reward** | - | 0.426 | 0.412 | 0.439 | **0.730** | **0.730** |

**Key Insights:**
- High patch similarity (>90%) strongly correlates with success
- Tasks 4 & 5 had near-identical rewards, but Task 5 failed tests
- ChromiumRL signals (compositor=1.0, touch=1.0) working correctly
- Emulator restart between tasks ensures clean state

---

## Two-Phase Workflow: Build Then Run

> **IMPORTANT FOR AI TOOLS**: This section explains the task execution architecture. Read this to understand how tasks are structured and executed.

### Overview

SWE-RL uses a **two-phase workflow** to separate infrastructure setup from task execution:

| Phase | Command | What It Does |
|-------|---------|--------------|
| **Build** | `./run build N` | Creates N task directories with Dockerfiles and metadata |
| **Run** | `./run N` | ONLY runs tasks that have existing directories |

**Key principle**: No directory = task doesn't run. This allows manual inspection and customization of Dockerfiles before execution.

### Credentials

The agent uses Gemini API via Google Cloud. Credentials are handled automatically:

```
secrets/
└── gcp-service-account.json   # Required: GCP service account with Vertex AI access
```

- **`./run`** automatically exports `GOOGLE_APPLICATION_CREDENTIALS`
- **Manual runs** require: `export GOOGLE_APPLICATION_CREDENTIALS="$(pwd)/secrets/gcp-service-account.json"`

The credentials are used by the agent on the **host machine** (not inside task containers).

### Directory Structure

```
SWE-RL/
├── secrets/
│   └── gcp-service-account.json        # GCP credentials (required)
│
├── tasks/                              # Task configurations
│   ├── PrismJS__prism-1853/           # One directory per task
│   │   ├── Dockerfile                  # REQUIRED - container build
│   │   ├── metadata.json               # Task metadata
│   │   └── patches/fix.patch           # Gold patch (if available)
│   │
│   └── carbon-design-system__carbon-10283/
│       ├── Dockerfile                  # Manually customized
│       └── metadata.json
│
├── output/                             # Run outputs
│   ├── summary.json                    # Results (infra/agent separated)
│   └── {instance_id}/{run_id}/
│       ├── trajectory.json
│       └── stats.json
```

### Phase 1: Build Task Directories

```bash
# Build 10 random task directories from SWE-bench Multimodal
./run build 10

# Build specific tasks
./run build --tasks PrismJS__prism-1853 grommet__grommet-2695

# Build all tasks from a specific repo
./run build --repo PrismJS/prism --limit 5

# Force rebuild existing directories
./run build 5 --force
```

**What `build` creates:**

1. **`Dockerfile`** - Generated from task metadata:
   ```dockerfile
   FROM node:18

   RUN apt-get update && apt-get install -y git curl patch ...

   WORKDIR /testbed
   RUN git clone ... && git checkout {base_commit}
   RUN {install_cmd}

   EXPOSE {serve_port}
   CMD ["{serve_cmd}"]
   ```

2. **`metadata.json`** - Task configuration:
   ```json
   {
     "instance_id": "PrismJS__prism-1853",
     "repo": "PrismJS/prism",
     "base_commit": "abc123...",
     "problem_statement": "Bug description...",
     "install_cmd": "npm install",
     "serve_cmd": "npm run dev",
     "serve_port": 3000,
     "node_version": "18"
   }
   ```

3. **`patches/fix.patch`** - Gold patch for comparison (if available)

### Phase 2: Run Tasks

```bash
# Run all tasks with existing directories (up to 10)
./run 10

# Run specific tasks (must have directories)
./run --tasks PrismJS__prism-1853

# Run tasks from a repo (only those with directories)
./run --repo PrismJS/prism
```

**Run behavior:**
- Only executes tasks with existing `tasks/{instance_id}/Dockerfile`
- Skips tasks without directories (with warning)
- Auto-stops stack after completion
- Saves results to `output/summary.json`

### Result Schema

Results track **infrastructure** and **agent** success separately:

```json
{
  "total_tasks": 5,
  "infrastructure_success": 3,
  "infrastructure_failed": 2,
  "agent_success": 1,
  "agent_failed": 2,
  "results": [
    {
      "instance_id": "PrismJS__prism-1853",
      "infrastructure_success": true,
      "agent_success": false,
      "error": "Agent couldn't solve",
      "error_type": "agent"
    },
    {
      "instance_id": "carbon-design-system__carbon-10283",
      "infrastructure_success": false,
      "agent_success": false,
      "error": "yarn install failed",
      "error_type": "infrastructure"
    }
  ]
}
```

**Definitions:**
- **`infrastructure_success`**: Docker built, container started, environment reset completed
- **`agent_success`**: Agent solved the problem (tests passed, visual reward > threshold)
- **`error_type`**: `"infrastructure"` (Docker/network) or `"agent"` (LLM/solving)

### Customizing Dockerfiles

When builds fail, manually edit the Dockerfile:

```bash
# 1. Check the error
cat output/summary.json | grep -A5 "carbon-design-system"

# 2. Edit the Dockerfile
vim tasks/carbon-design-system__carbon-10283/Dockerfile

# 3. Common fixes:
#    - Change Node version: FROM node:16
#    - Add OpenSSL legacy: ENV NODE_OPTIONS="--openssl-legacy-provider"
#    - Fix yarn: RUN yarn install --ignore-engines
#    - Add retry: RUN for i in 1 2 3; do apt-get update && break; done

# 4. Re-run (no rebuild needed, uses existing directory)
./run 1
```

### CLI Commands Reference

```bash
# Build commands (runs on host - just creates files)
./run build 10                                  # Build 10 random tasks
./run build --tasks TASK1 TASK2                 # Build specific tasks
./run build --repo ORG/REPO --limit 5           # Build from repo

# Run commands (runs in Docker container)
./run 10                                        # Run up to 10 tasks
./run --tasks TASK1                             # Run specific task

# Direct container access (for debugging)
docker compose run --rm agent python -m swe_rl.cli run INSTANCE_ID
docker compose run --rm agent python -m swe_rl.cli collect --limit 5

# Info commands
docker compose run --rm agent python -m swe_rl.cli list
docker compose run --rm agent python -m swe_rl.cli list-configs
```

> **Note:** The agent runs inside a Docker container, not on the host. This ensures reproducibility and isolation.

---

## Common Issues and Fixes

> **FOR AI TOOLS**: This section documents known failure patterns and their solutions. Use this to diagnose and fix issues.

> **Note:** For CDP/browser connectivity issues, see [CDP/Browser Issues](#cdpbrowser-issues) in the Quickstart section.

### Infrastructure Failures

#### 1. Docker Build: `apt-get` fails (exit code 100)

**Symptom:**
```
The command 'apt-get update' returned a non-zero code: 100
```

**Cause:** Transient network issues or stale package lists.

**Fix:** Add retry logic to Dockerfile:
```dockerfile
# Replace this:
RUN apt-get update && apt-get install -y ...

# With this:
RUN for i in 1 2 3; do apt-get update && break || sleep 5; done && \
    apt-get install -y ...
```

#### 2. Docker Build: `yarn install` fails (exit code 1 or 9)

**Symptom:**
```
error An unexpected error occurred: "ENOENT: no such file or directory"
yarn install failed with exit code 1
```

**Causes & Fixes:**

| Cause | Fix |
|-------|-----|
| Peer dependency conflicts | `yarn install --ignore-engines` |
| Lockfile issues | `RUN rm -rf yarn.lock` before install |
| Node version mismatch | Change `FROM node:XX` to correct version |
| Network timeout | Add `--network-timeout 100000` |

**Example fixed Dockerfile:**
```dockerfile
FROM node:16  # Older projects often need Node 16

ENV NODE_OPTIONS="--openssl-legacy-provider"
ENV CI=true

# Remove stale lockfile
RUN rm -rf yarn.lock

# Install with fallbacks
RUN yarn install --ignore-engines --ignore-optional || \
    yarn install --ignore-scripts
```

#### 3. Docker Build: OpenSSL errors

**Symptom:**
```
Error: error:0308010C:digital envelope routines::unsupported
ERR_OSSL_EVP_UNSUPPORTED
```

**Cause:** Node 17+ uses OpenSSL 3.0, which breaks older webpack/babel.

**Fix:** Add to Dockerfile:
```dockerfile
ENV NODE_OPTIONS="--openssl-legacy-provider"
```

#### 4. Server never becomes ready

**Symptom:**
```
Waiting for http://172.18.0.X:3000/ to be ready...
[timeout after 120s]
```

**Causes & Fixes:**

| Cause | Fix |
|-------|-----|
| Wrong serve command | Check `metadata.json` serve_cmd |
| Port mismatch | Ensure serve_port matches CMD |
| Build required first | Add `RUN npm run build` before CMD |
| Dev server binds to 127.0.0.1 | Add `--host 0.0.0.0` to serve command |

### Agent Failures

#### 1. Gemini API rate limit (429)

**Symptom:**
```
error": "429 POST https://aiplatform.googleapis.com/.../generateContent: Resource exhausted
```

**Cause:** Too many requests to Gemini API.

**Fixes:**
- Wait and retry (rate limits reset quickly)
- Reduce concurrent tasks
- Use a different GCP project
- Request quota increase from Google

#### 2. Connection aborted

**Symptom:**
```
"error": "('Connection aborted.', RemoteDisconnected('Remote end closed connection'))"
```

**Cause:** Network instability or API timeout.

**Fix:** Usually transient - retry the task.

#### 3. Agent corrupts file with escaping issues

**Symptom:**
- Agent identifies correct fix
- Edit action introduces syntax errors
- Build fails with "Unterminated string" or "Invalid regex"

**Cause:** Agent struggles with escaping special characters (regex, quotes, backslashes) when using the `edit` action.

**Workarounds:**
- Agent can use `exec` with `sed` or `git checkout` to restore
- Agent can use `git diff` to apply patches
- Future: Add a `patch` action type for diffs

#### 4. Agent submits without testing

**Symptom:**
- Agent makes a code change
- Agent submits without running tests
- Tests would have failed

**Cause:** Agent behavior - should be trained to always test.

**No fix currently** - this is an agent training issue.

### Recent Fixes (January 2026)

#### 1. Patch Similarity Reward Implementation

**Feature:** Added patch similarity as a 4th reward category using Python's `difflib.SequenceMatcher`.

**Why it matters:** Previous reward signals (visual, semantic, ChromiumRL) only measured *output correctness*. Patch similarity measures *code correctness* - how closely the agent's changes match the known-good gold patch from SWE-bench.

**Implementation:**
```python
# swe_rl/rewards/patch_similarity.py
from difflib import SequenceMatcher

def compute_patch_similarity(gold_patch: str, agent_diff: str) -> PatchSimilarityReward:
    """Compare agent's git diff to gold patch using SequenceMatcher."""
    # Normalize and compare content lines
    gold_lines = normalize_patch(gold_patch)
    agent_lines = normalize_patch(agent_diff)

    similarity = SequenceMatcher(None, gold_lines, agent_lines).ratio()

    return PatchSimilarityReward(
        similarity=similarity,
        file_similarities=per_file_breakdown,
        gold_files=extract_files(gold_patch),
        agent_files=extract_files(agent_diff),
    )
```

**Results:**
- Tasks with >90% patch similarity strongly correlate with success
- Provides interpretable per-file breakdown
- Works for any language/framework (not just frontend)

#### 2. Success Criteria Fix

**Bug:** Tasks were marked as successful even when the agent made no code changes (just ran tests that happened to pass).

**Fix:** Success now requires ALL of:
1. `agent_made_changes = True` (agent modified at least one file)
2. `tests_passed = True` (tests pass after changes)
3. `visual_reward > 0.85` (visual similarity above threshold)

**Implementation (`swe_rl/collection/collect.py:102-117`):**
```python
# Success requires:
# 1. Agent made some code changes (can't succeed without changing anything)
# 2. Tests passed
# 3. Visual reward above threshold
patch_info = info.get("patch_reward", {})
agent_made_changes = len(patch_info.get("agent_files", [])) > 0
tests_passed = info.get("tests_passed", False)
visual_ok = trajectory.final_visual_reward > 0.85

success = agent_made_changes and tests_passed and visual_ok

if not agent_made_changes and tests_passed:
    logger.warning("Tests passed but agent made no code changes - not marking as success")
```

#### 3. Emulator Restart Between Tasks

**Bug:** Browser state accumulated between tasks causing CDP connection issues and stale responses.

**Fix:** Mandatory emulator restart between every task.

**Implementation:**
```python
# Between tasks:
docker_client.containers.get("android-world").restart()
# Wait for healthy (~60-70s warmup)
```

### Infrastructure Issues (Fixed in January 2026)

#### 1. Android 15 → Android 14 Migration (Chrome Remote Debugging)

**Symptom:**
```
CDP setup failed after 5 attempts
DevTools socket not found
```

**Cause:** Chrome/WootzApp on Android 15 (API 35) doesn't create the DevTools remote debugging socket, even with correct command-line flags. This is a known regression in Android 15.

**Fix:** Downgraded to Android 14 (API 34) in the Dockerfile:
```dockerfile
# android_world/Dockerfile
ENV EMULATOR_NAME="Pixel_6_API_34"
ENV EMULATOR_DEVICE="pixel_6"
ENV ANDROID_API_LEVEL=34

# Install Android 14 system image
RUN sdkmanager "system-images;android-34;google_apis;x86_64"
```

**Verification:**
```bash
# Check emulator is running API 34
docker exec android-world adb shell getprop ro.build.version.sdk
# Expected: 34

# Verify Chrome creates DevTools socket
docker exec android-world adb shell "cat /proc/net/unix | grep chrome_devtools"
# Expected: @chrome_devtools_remote (or wootzapp_world_devtools for WootzApp)
```

#### 3. WootzApp APK Installation Timing

**Symptom:**
```
FATAL ERROR: WootzApp is NOT installed!
BROWSER=wootzapp is configured but package 'com.wootzapp.web' was not found.
```

**Cause:** The WootzApp APK (214MB) takes ~60-90 seconds to install. The `cdp-bridge` service starts before installation completes.

**Fix:** Added marker file synchronization between `install-apks` and `cdp-bridge` services:

```bash
# install-apks service creates marker when done:
touch /tmp/install-apks-done

# cdp-bridge waits for marker before verifying browser:
wait_for_apk_install() {
    local marker="/tmp/install-apks-done"
    while [ ! -f "$marker" ] && [ $waited -lt 300 ]; do
        sleep 2
        waited=$((waited + 2))
    done
}
```

The `./run` script also waits for the container to be fully healthy before proceeding.

#### 4. WebSocket Message Size Limit (Accessibility Trees)

**Symptom:**
```
aiohttp.http_exceptions.PayloadEncodingError: Message size 4543733 exceeds limit 4194304
```

**Cause:** Default aiohttp WebSocket limit is 4MB. Large pages (like Storybook) produce accessibility trees >4MB.

**Fix:** Updated `cdp_client.py` to use `max_msg_size=50*1024*1024` (50MB):
```python
self.ws = await self.session.ws_connect(
    ws_url,
    max_msg_size=50 * 1024 * 1024,  # 50MB for large accessibility trees
)
```

#### 5. Chrome Renderer Crashes (shm_size)

**Symptom:**
```
[logcat] ActivityManager: Killing...sandboxed_process0...
[logcat] Child process died (type=6)
[logcat] lowmemorykiller: kill
```

CDP connection works initially but Chrome/WootzApp crashes during heavy pages.

**Cause:** Docker's default `/dev/shm` size is 64MB. Chrome needs much more for renderer processes.

**Fix:** Added `shm_size: 2gb` to `docker-compose.yml`:
```yaml
android:
  # Critical for Chrome/Chromium stability - default 64MB causes renderer crashes
  shm_size: 2gb
```

#### 6. Semantic Rewards Not Saved to Trajectory

**Symptom:** Logs show semantic rewards computed but `trajectory.json` has all zeros for semantic fields.

**Cause:**
1. `TrajectoryStep` dataclass was missing semantic reward fields
2. `cli.py` wasn't extracting semantic values from `info` dict
3. `trajectory.add_reward()` wasn't accepting semantic parameters

**Fix:** Three-part fix:
1. Added fields to `TrajectoryStep`:
```python
semantic_role_distribution: float = 0.0
semantic_text_content: float = 0.0
semantic_interactive: float = 0.0
semantic_landmarks: float = 0.0
semantic_hierarchical: float = 0.0
semantic_form_state: float = 0.0
semantic_total: float = 0.0
```

2. Updated `cli.py` to extract and pass semantic values:
```python
sr = info.get("semantic_reward", {})
trajectory.add_reward(
    step_index=step,
    semantic_role_distribution=sr.get("role_distribution", 0.0),
    semantic_text_content=sr.get("text_content", 0.0),
    # ... etc
)
```

3. Updated `add_reward()` method signature to accept all semantic parameters.

#### 7. Chrome vs WootzApp Command Line Flags

**Symptom:** Chrome (standard Android Chrome) doesn't create DevTools socket even with correct command line file.

**Cause:** Standard Chrome APK (version 124+) ignores command line flags. Only debug builds or WootzApp read `/data/local/tmp/chrome-command-line`.

**Fix:** Use WootzApp as the default browser (already set in `docker-compose.yml`):
```yaml
environment:
  - BROWSER=${BROWSER:-wootzapp}
```

Chrome will **not** work for ChromiumRL features. WootzApp is required.

### Debugging Commands

```bash
# Check Docker build logs
docker build -t test-task tasks/INSTANCE_ID/ 2>&1 | tail -50

# Test container manually
docker run -it --rm -p 3000:3000 test-task

# Check if server is running inside container
docker exec CONTAINER_ID curl -s localhost:3000

# View agent logs during run
tail -f /tmp/claude/*/bfebbd3.output

# Check summary after run
cat output/summary.json | python3 -m json.tool

# Find infrastructure vs agent failures
cat output/summary.json | grep -E '"infrastructure_success"|"agent_success"'
```

See [Quickstart](#quickstart) for manual steps.

---

## Table of Contents

- [TL;DR - "Run SWE-RL"](#tldr---run-swe-rl)
- [Latest Run Results](#latest-run-results-january-2026)
- [Two-Phase Workflow: Build Then Run](#two-phase-workflow-build-then-run)
- [Common Issues and Fixes](#common-issues-and-fixes)
- [Vision](#vision)
- [The Problem](#the-problem)
- [Our Solution](#our-solution)
- [Strategic Advantages](#strategic-advantages)
- [Technical Approach](#technical-approach)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Browser Selection](#browser-selection)
- [Development Guide](#development-guide)
- [Research Context](#research-context)
- [Known Limitations](#known-limitations)
- [ChromiumRL: Now Implemented](#chromiumrl-now-implemented)

---

## Vision

The next generation of AI coding assistants must understand software the way humans do—not just through text and tests, but through **visual perception**. When a developer reports that "the chart is clipped" or "the button is invisible," they're describing something they *see*. Current AI systems cannot learn from this feedback because they have no visual grounding.

SWE-RL bridges this gap by introducing **visual reward signals** into the reinforcement learning loop for code-fixing agents. We capture what the code actually renders in a real browser and compare it to a known-good reference. This creates a training signal that reflects human perception of software correctness.

**Our thesis**: AI agents that can see their code running will fix bugs that text-only agents cannot detect, leading to more capable and aligned software engineering assistants.

---

## The Problem

Traditional software engineering benchmarks like SWE-bench evaluate code changes through test pass rates. But frontend bugs are fundamentally different: **they're visual**. A chart library can pass every unit test while still rendering clipped data points. A CSS change can break layouts without triggering any assertions. These bugs are invisible to traditional evaluation—you have to *see* them.

### Example: Chart.js Issue #8650

```
Bug:     The rightmost data point gets cut off in line charts
Cause:   Layout padding doesn't account for point radius
Result:  All tests pass, but the chart is visually broken
```

This class of bugs—rendering issues, layout problems, visual regressions—represents a **significant portion of real-world frontend issues** that current AI coding agents cannot properly evaluate or learn from.

### The Evaluation Gap

| Bug Type | Test-Based Evaluation | Visual Evaluation |
|----------|----------------------|-------------------|
| Logic errors | Detectable | Detectable |
| Type errors | Detectable | Detectable |
| **Rendering bugs** | Often missed | **Detectable** |
| **Layout issues** | Often missed | **Detectable** |
| **Visual regressions** | Often missed | **Detectable** |

Without visual signals, agents trained purely on test outcomes will never learn to fix—or even recognize—an entire category of real-world bugs.

---

## Our Solution

SWE-RL introduces **multi-signal reward computation** for training AI agents on frontend bug fixing. Instead of only checking if tests pass, we capture **9 different signals** from the browser via Chrome DevTools Protocol (CDP) and compute a weighted composite reward.

### The Multi-Signal Reward Pipeline

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          TRAINING LOOP                                    │
│                                                                           │
│    Agent                    Environment                    Reward         │
│    ┌────┐                   ┌─────────┐               ┌──────────────┐   │
│    │Edit│ ──action──────────▶│ Apply   │               │ Multi-Signal │   │
│    │Code│                   │ Patch   │               │   Compute    │   │
│    └────┘                   └────┬────┘               │              │   │
│       ▲                          │                    │ • Visual     │   │
│       │                          ▼                    │ • DOM        │   │
│       │                    ┌─────────┐                │ • A11y       │   │
│       │                    │ Render  │ ──CDP signals──▶│ • Layout     │   │
│       │                    │ in      │                │ • Vitals     │   │
│       │                    │ Chrome  │                │ • Console    │   │
│       │                    └─────────┘                │ • Perf       │   │
│       │                                               └──────┬───────┘   │
│       │                                                      │           │
│       └────────────────────reward────────────────────────────┘           │
│                                                                           │
│    reward = Σ(weight_i × signal_i) for 9 signal types                    │
└──────────────────────────────────────────────────────────────────────────┘
```

### Reward Signal Composition

SWE-RL uses **4 major reward categories** combining browser signals with code analysis:

| Category | Components | Purpose |
|----------|------------|---------|
| **Visual** | SSIM screenshot similarity | Perceptual correctness |
| **Semantic** | 6-dimension accessibility tree comparison | Structural correctness |
| **ChromiumRL** | Layout timing, CLS attribution, compositor, touch fidelity | Performance correctness |
| **Patch Similarity** | difflib comparison to gold patch | Functional correctness |

```python
from swe_rl.rewards import compute_multi_signal_reward

# Multi-signal reward (4 categories, 10+ dimensions)
reward = compute_multi_signal_reward(
    # Visual
    visual=0.97,                    # SSIM screenshot similarity

    # Semantic (6 dimensions)
    semantic_role_distribution=0.85, # ARIA role comparison
    semantic_text_content=0.80,      # Text similarity
    semantic_interactive=0.90,       # Interactive element comparison
    semantic_landmarks=1.0,          # Landmark structure
    semantic_hierarchical=0.92,      # Tree depth/structure
    semantic_form_state=1.0,         # Form field states

    # ChromiumRL (4 dimensions)
    chromiumrl_layout=0.68,          # Per-element layout timing
    chromiumrl_cls=0.75,             # CLS attribution details
    chromiumrl_compositor=1.0,       # GPU layer efficiency
    chromiumrl_touch=1.0,            # Touch event fidelity

    # Patch Similarity (NEW)
    patch_similarity=0.95,           # Code diff similarity to gold patch
)

print(f"Total reward: {reward.total:.4f}")  # Weighted composite
print(f"Issues: {reward.issues}")           # Interpretable feedback
```

This multi-signal approach enables agents to:
- Receive **richer gradient signals** with 10+ dimensions instead of 1
- Detect **structural bugs** (missing elements, broken accessibility)
- Get **interpretable feedback** on what's wrong
- Learn from **performance metrics** (memory leaks, slow scripts)
- **Compare code changes** to known-good patches for functional correctness

---

## Strategic Advantages

### 1. First Visual RL Framework for SWE-bench

SWE-RL is the first system to bring visual perception to the SWE-bench ecosystem. While prior work focuses on test-based evaluation, we extend the paradigm to multimodal, perceptual assessment.

### 2. Real Browser Rendering

We use a **real Android Chrome browser** via Chrome DevTools Protocol (CDP), not synthetic or headless rendering. This ensures:
- Production-accurate rendering behavior
- Real-world font rendering, anti-aliasing, and layout
- Mobile and desktop viewport testing
- Ground truth that matches what users actually see

### 3. Grounded in Real GitHub Issues

Tasks come from **SWE-bench Multimodal**, a curated dataset of 617 real GitHub issues from 17 popular JavaScript repositories. These aren't synthetic benchmarks—they're actual bugs reported by real developers with visual artifacts showing before/after states.

### 4. Reproducible Infrastructure

The entire system runs in Docker containers:
- **No host dependencies** beyond Docker and KVM
- **Consistent environments** across development and CI/CD
- **Isolated execution** prevents interference between tasks
- **Portable** to any cloud or local environment

### 5. Extensible Framework

Built on Prime Environments, supporting **90+ RL benchmarks** across domains. The modular architecture makes it straightforward to:
- Add new task types and repositories
- Implement alternative reward functions
- Integrate with different agent frameworks
- Scale to distributed training

### 6. Trajectory Collection for SFT

Every agent interaction is logged as a **trajectory** with full state, action, thought, and reward history. These trajectories can be used directly for supervised fine-tuning, creating a flywheel for continuous improvement.

---

## Technical Approach

### Why SWE-bench Multimodal?

We chose [SWE-bench Multimodal](https://www.swebench.com/multimodal) as our foundation because:

1. **Real bugs from real projects**: 617 issues from Chart.js, D3, Plotly, React, Vue, and 12 other major JavaScript libraries
2. **Visual ground truth**: Each issue includes before/after screenshots showing what "fixed" looks like
3. **Patch availability**: Known-good patches enable gold screenshot capture
4. **Community validation**: Built on the SWE-bench methodology, widely adopted in AI coding research

**Supported Repositories:**
- **Visualization**: Chart.js, D3, Plotly, OpenLayers
- **UI Frameworks**: React, Vue, Angular
- **Design Systems**: Carbon, Grommet, Alibaba Fusion
- **CSS Frameworks**: Tailwind, Bootstrap
- **Code Tools**: Prettier, ESLint, Highlight.js, Prism

### Why Android Emulator?

We use a real Android emulator running Chrome because:

| Alternative | Why Not |
|-------------|---------|
| Headless Chrome | Rendering differs from real browsers; no GPU acceleration |
| Puppeteer screenshots | Limited to single process; no mobile viewport testing |
| Selenium | Slow, flaky, requires complex setup |
| **Android Chrome** | **Real rendering, CDP access, mobile + desktop viewports** |

The Android emulator provides:
- **Real Chrome rendering engine** with full GPU acceleration
- **Viewport control**: Test both mobile (default) and desktop (1280x720) layouts
- **Chrome DevTools Protocol**: Programmatic control via WebSocket
- **Production parity**: Same browser millions of users run

### CDP Infrastructure Setup

Chrome DevTools Protocol (CDP) enables programmatic browser control via WebSocket. Here's how it's wired in SWE-RL:

#### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│               Docker Container: android-world                    │
│                                                                  │
│  ┌─────────────┐     ┌─────────────┐     ┌──────────────────┐  │
│  │   Android   │     │   Chrome    │     │   cdp-bridge     │  │
│  │  Emulator   │────▶│   Browser   │────▶│   (s6 service)   │  │
│  │  (Pixel 6)  │     │ --remote-   │     │                  │  │
│  │             │     │ debugging   │     │  socat bridge    │  │
│  └─────────────┘     └─────────────┘     └──────────────────┘  │
│                            │                      │             │
│                   Port 9222 (internal)            │             │
│                   unix:chrome_devtools_remote     │             │
│                            │                      │             │
│                      adb forward ─────────────────┘             │
│                            │                                    │
│                      socat TCP-LISTEN:9224 ◀───────────────────┘│
└────────────────────────────┼────────────────────────────────────┘
                             │
                             ▼ Port 9224 (exposed)
                    External CDP Clients
                    (SWE-RL agent, test scripts)
```

#### How It Works

1. **Chrome launches with remote debugging**:
   ```bash
   chrome --remote-debugging-port=9222
   ```

2. **ADB forwards the Unix socket**:
   ```bash
   adb forward tcp:9222 localabstract:chrome_devtools_remote
   ```

3. **Socat bridges to external port**:
   ```bash
   socat TCP-LISTEN:9224,fork TCP:localhost:9222
   ```

4. **s6-overlay manages the service** (`android_world/docker_setup/s6/cdp-bridge/run`):
   - Auto-restarts on failure
   - Waits for Chrome to be ready
   - Handles reconnection

#### Connecting to CDP

**From host machine:**
```bash
# Check CDP is accessible
curl -s http://localhost:9224/json/version

# Expected response:
{
  "Android-Package": "com.android.chrome",
  "Browser": "Chrome/109.0.5414.123",
  "Protocol-Version": "1.3",
  ...
}

# List available targets (tabs)
curl -s http://localhost:9224/json
```

**From Python:**
```python
from swe_rl.browser import CDPClient

async with CDPClient("http://localhost:9224") as cdp:
    # Set desktop viewport (1280x720)
    await cdp.set_desktop_mode(width=1280, height=720)

    # Navigate to a page
    await cdp.navigate("http://task-container:3000/")

    # Capture screenshot (base64)
    screenshot = await cdp.capture_screenshot()

    # Execute JavaScript
    result = await cdp.evaluate("document.title")

    # Get DOM tree
    doc = await cdp.get_document()

    # Get accessibility tree
    ax_tree = await cdp.get_full_ax_tree()

    # Get performance metrics
    await cdp.enable_performance()
    metrics = await cdp.get_performance_metrics()
```

#### CDP Domains Used

| Domain | Methods | Purpose |
|--------|---------|---------|
| **Page** | `navigate`, `captureScreenshot` | Navigation, screenshots |
| **DOM** | `getDocument`, `getBoxModel` | DOM tree, element bounds |
| **Runtime** | `evaluate`, `exceptionThrown` | JS execution, errors |
| **Accessibility** | `getFullAXTree` | Accessibility tree |
| **DOMSnapshot** | `captureSnapshot` | Full layout with bounds |
| **Performance** | `enable`, `getMetrics` | Memory, script timing |
| **Emulation** | `setDeviceMetricsOverride` | Viewport control |

#### Troubleshooting CDP

```bash
# Check if android-world container is healthy
docker ps | grep android-world

# View CDP bridge logs
docker logs android-world 2>&1 | grep -i cdp

# Restart Chrome in emulator
docker exec android-world adb shell am force-stop com.android.chrome
docker exec android-world adb shell am start \
  -n com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity

# Re-establish ADB forward (if lost)
docker exec android-world adb forward tcp:9222 localabstract:chrome_devtools_remote

# Test CDP WebSocket directly
wscat -c ws://localhost:9224/devtools/page/0
```

### Multi-Signal Rewards

SWE-RL captures **4 reward categories with 10+ signals**, providing a much richer reward signal than screenshot-only approaches:

#### Reward Categories

| Category | Signals | Weight | What It Measures |
|----------|---------|--------|------------------|
| **Visual** | SSIM | ~20% | Perceptual pixel similarity |
| **Semantic** | 6 accessibility tree dimensions | ~20% | Role distribution, text content, interactive elements, landmarks, hierarchy, form state |
| **ChromiumRL** | 4 browser signals | ~14% | Layout timing, CLS attribution, compositor layers, touch fidelity |
| **Patch Similarity** | difflib comparison | ~20% | How closely agent's code matches gold patch |
| **Other** | Web Vitals, Console, Performance | ~26% | CLS, LCP, INP, JS errors, memory usage |

#### Detailed Signal Breakdown

| Signal | Source | What It Measures |
|--------|--------|------------------|
| **Visual (SSIM)** | Screenshot | Perceptual pixel similarity |
| **Semantic Role Distribution** | Accessibility.getFullAXTree | ARIA role comparison |
| **Semantic Text Content** | Accessibility.getFullAXTree | Text content similarity |
| **Semantic Interactive** | Accessibility.getFullAXTree | Interactive element comparison |
| **Semantic Landmarks** | Accessibility.getFullAXTree | Landmark structure |
| **Semantic Hierarchical** | Accessibility.getFullAXTree | Tree depth/structure |
| **Semantic Form State** | Accessibility.getFullAXTree | Form field states |
| **ChromiumRL Layout** | ChromiumRL.getLayoutTimings | Per-element layout timing |
| **ChromiumRL CLS** | ChromiumRL.getCLSAttribution | Layout shift root cause |
| **ChromiumRL Compositor** | ChromiumRL.getCompositorLayers | GPU layer efficiency |
| **ChromiumRL Touch** | ChromiumRL.getTouchTraces | Touch event fidelity |
| **Patch Similarity** | difflib.SequenceMatcher | Code diff to gold patch |
| **CLS** | PerformanceObserver (JS) | Cumulative Layout Shift |
| **LCP** | PerformanceObserver (JS) | Largest Contentful Paint |
| **INP** | PerformanceObserver (JS) | Interaction to Next Paint |
| **Console Errors** | Runtime events | JS errors/exceptions penalty |
| **Performance** | Performance.getMetrics | Memory, script duration |

#### Why Multi-Signal is Better Than Visual-Only

We tested on 3 real frontend bug tasks. Multi-signal rewards detected bugs **up to 2x better**:

| Task | Bug Type | Visual-Only Δ | Multi-Signal Δ | Improvement |
|------|----------|---------------|----------------|-------------|
| real_task1 | CSS/A11y | +0.0123 | **+0.0224** | **1.8x** |
| real_task2 | DOM/Layout | +0.0345 | **+0.0698** | **2.0x** |
| real_task3 | Visual | +0.0142 | +0.0113 | 0.8x |

**Task 2 breakdown** (most dramatic improvement):
```
Signal           Buggy → Fixed   What It Caught
─────────────────────────────────────────────────
Visual:          0.965 → 1.000   Small pixel difference
DOM Structure:   0.875 → 1.000   Missing elements (12.5%)
Accessibility:   0.750 → 1.000   Broken a11y tree (25%)
Layout:          0.840 → 1.000   Layout shifted
```

The buggy version was missing DOM elements and had broken accessibility—issues that visual-only rewards barely detected but multi-signal caught clearly.

#### Signal Capture Code

```python
from swe_rl.browser import CDPClient, inject_vitals_observer, get_web_vitals
from swe_rl.rewards import (
    capture_dom_tree, compute_dom_similarity,
    capture_accessibility_tree, compute_accessibility_similarity,
    capture_performance_metrics, compute_performance_reward,
    compute_multi_signal_reward,
)

async with CDPClient("http://localhost:9224") as cdp:
    # Inject Web Vitals observer
    await inject_vitals_observer(cdp)

    # Capture all signals
    dom_tree = await capture_dom_tree(cdp)
    ax_tree = await capture_accessibility_tree(cdp)
    vitals = await get_web_vitals(cdp)
    perf = await capture_performance_metrics(cdp)
    screenshot = await cdp.capture_screenshot()

    # Compute reward comparing to gold
    reward = compute_multi_signal_reward(
        visual=compute_screenshot_similarity(gold_screenshot, screenshot),
        dom_structure=compute_dom_similarity(gold_dom, dom_tree),
        accessibility=compute_accessibility_similarity(gold_ax, ax_tree),
        cls=vitals.cls_reward,
        lcp=vitals.lcp_reward,
        # ... other signals
    )
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Docker Network: swe-rl-net                     │
│                                                                          │
│  ┌────────────────┐       ┌────────────────┐       ┌────────────────┐   │
│  │     Agent      │  CDP  │    Android     │  HTTP │     Task       │   │
│  │   Container    │──────▶│   Container    │◀──────│   Container    │   │
│  │                │       │                │       │                │   │
│  │  • swe_rl/     │       │  • Emulator    │       │  • Buggy repo  │   │
│  │  • Gemini API  │       │  • Chrome      │       │  • npm serve   │   │
│  │  • Orchestrate │◀──────│  • Screenshot  │       │  • Port 3000   │   │
│  │  • Compute     │  PNG  │  • Navigate    │       │                │   │
│  │    Reward      │       └────────────────┘       └────────────────┘   │
│  └────────────────┘                                                      │
│          │                                                               │
│          │         ┌────────────────┐                                    │
│          └────────▶│    Gold        │ (temporary, for gold screenshot)   │
│                    │   Container    │                                    │
│                    └────────────────┘                                    │
│                                                                          │
│          reward = SSIM(current_screenshot, gold_screenshot)              │
└─────────────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Reset**: Agent spawns a Task container with buggy code at the issue's base commit
2. **Gold Capture**: System spawns a temporary Gold container with the fix applied, captures all reference signals (screenshot, DOM, A11y, layout)
3. **Agent Loop**: Agent reads code, makes edits, executes commands in the Task container
4. **Signal Capture**: After each action, CDP captures 9 signal types from Chrome
5. **Reward Computation**: Multi-signal comparison produces weighted composite reward with interpretable issues
6. **Trajectory Logging**: Full state, action, thought, and reward saved for SFT

### Key Technologies

| Component | Technology | Purpose |
|-----------|------------|---------|
| Browser Automation | Chrome DevTools Protocol (CDP) | WebSocket-based control, 9 signal types |
| Visual Similarity | SSIM (scikit-image) | Perceptual image comparison |
| DOM/A11y Analysis | CDP DOM + Accessibility domains | Structural tree comparison |
| Web Vitals | PerformanceObserver (JS injection) | CLS, LCP, INP metrics |
| Layout Analysis | CDP DOMSnapshot domain | Bounding box IoU, shift detection |
| Performance | CDP Performance domain | Memory, script duration |
| Container Orchestration | Docker + Docker Compose | Isolated, reproducible execution |
| Process Supervision | s6-overlay | Reliable service management |
| LLM Agent | Gemini API (Vertex AI) | Reasoning and code editing |
| Dataset | HuggingFace Datasets | SWE-bench Multimodal loading |

---

## Quickstart

### Prerequisites

- **Docker** and **Docker Compose** (v2.0+)
- **Linux with KVM support** (`/dev/kvm` for Android emulator acceleration)
- **8GB+ RAM** recommended (Android emulator requires ~4GB)
- **WootzApp APK** (x86_64 build for emulator)
- **GCP Service Account** with Vertex AI API access (for Gemini-powered agent)

### Step 1: Clone Repository

```bash
git clone https://github.com/your-org/swe-rl.git
cd swe-rl
```

### Step 2: Add Required Files

**Two files are required before running:**

```bash
# 1. WootzApp APK (REQUIRED)
# Download WootzApp x86_64 APK and place it here:
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/WootzApp-x86_64.apk

# 2. GCP Service Account JSON (REQUIRED for Gemini API)
mkdir -p secrets
cp /path/to/your-service-account.json secrets/gcp-service-account.json
```

**Verify files exist:**
```bash
ls -la android_world/docker_setup/apks/WootzApp-x86_64.apk
ls -la secrets/gcp-service-account.json
```

### Step 3: Build and Start

```bash
# Build containers (first run takes ~10-15 minutes)
docker compose build

# Start the Android emulator with WootzApp
BROWSER=wootzapp docker compose up -d android

# Wait for healthy status (takes ~2 minutes)
docker compose ps
# Expected: android-world   Up X minutes (healthy)
```

### Step 4: Run the 3 Codegen Tests

The repository includes 3 test tasks in `scripts/test_tasks/`:
- `real_task1` - Button color bug
- `real_task2` - Layout alignment bug
- `real_task3` - Text styling bug

**Run the tests:**

```bash
# Install Python dependencies on host
pip install -e .

# Run all 3 codegen tasks with WootzApp
python scripts/test_wootzapp_tasks.py
```

**Expected output:**
```
============================================================
WootzApp Visual Reward Test
============================================================

Cleaning up orphaned containers...
Setting up WootzApp (socket: wootzapp_world_devtools)...
CDP connected to WootzApp

============================================================
Testing: real_task1
============================================================
Building images...
Starting GOLD container...
  Captured GOLD screenshot
Starting BUGGY container...
  Captured BUGGY screenshot
Starting FIXED container...
  Captured FIXED screenshot

Results:
  Buggy vs Gold: 0.8234
  Fixed vs Gold: 0.9891
  Improvement:   +0.1657
  Status: PASS

... (repeats for real_task2 and real_task3)

============================================================
SUMMARY
============================================================
real_task1: +0.1657 (PASS)
real_task2: +0.1423 (PASS)
real_task3: +0.0892 (PASS)

Total: 3/3 passed
```

Screenshots are saved to `output/wootzapp_tests/`.

### Step 5: Clean Shutdown

```bash
# Recommended: use the run script
./run stop

# Or manually:
docker compose down --remove-orphans

# Verify no orphaned containers remain
docker ps -a | grep -E 'gold|buggy|fixed' || echo "Clean!"
```

### Troubleshooting

| Error | Solution |
|-------|----------|
| `ERROR: WootzApp APK not found!` | Place APK at `android_world/docker_setup/apks/WootzApp-x86_64.apk` |
| `ERROR: GCP Service Account JSON not found!` | Place JSON at `secrets/gcp-service-account.json` |
| `CDP connection failed` | Wait for emulator to be healthy: `docker compose ps` |
| `Container android-world unhealthy` | Check logs: `docker compose logs android` |

> **Note:** For Docker build failures and agent issues, see [Common Issues and Fixes](#common-issues-and-fixes).

### CDP/Browser Issues

#### 1. ChromiumRL Not Detected (Shows "0 custom domains")

**Problem**: `Schema.getDomains` returns 0 custom domains even though ChromiumRL is compiled in.

**Root Cause**: `Schema.getDomains` returns a **hardcoded list** from Chromium's `schema_handler.cc`, NOT the actual available domains. Custom domains like ChromiumRL are not included in this list.

**Solution**: Test ChromiumRL directly by calling `ChromiumRL.enable`:
```python
# WRONG - will not find ChromiumRL
result = await cdp.send("Schema.getDomains")
# Returns hardcoded list, ChromiumRL not included

# CORRECT - test directly
result = await cdp.send("ChromiumRL.enable", {})
# Works if ChromiumRL is compiled in
await cdp.send("ChromiumRL.disable", {})
```

The `./run` script handles this automatically.

#### 2. Page.enable Timeout (CDP connects but commands timeout)

**Problem**: CDP endpoint responds to `/json/version` but `Page.enable` times out after 30 seconds.

**Root Cause**: Stale browser tabs from previous sessions are unresponsive. The browser has zombie tabs that accept WebSocket connections but don't process commands.

**Solution**: Clean up stale tabs before connecting:
```python
# Connect to browser-level WebSocket (always works)
async with websockets.connect('ws://localhost:9224/devtools/browser') as ws:
    # Get all targets
    await ws.send(json.dumps({'id': 1, 'method': 'Target.getTargets'}))
    response = await ws.recv()
    targets = json.loads(response)['result']['targetInfos']

    # Close all page targets
    for t in targets:
        if t['type'] == 'page':
            await ws.send(json.dumps({
                'id': 2,
                'method': 'Target.closeTarget',
                'params': {'targetId': t['targetId']}
            }))

    # Create fresh tab
    await ws.send(json.dumps({
        'id': 3,
        'method': 'Target.createTarget',
        'params': {'url': 'about:blank'}
    }))
```

The `./run` script does this automatically in the `cleanup_stale_tabs` function.

#### 3. CDP Bridge Not Responding After Browser Restart

**Problem**: Manually restarting WootzApp breaks CDP connectivity.

**Root Cause**: The `cdp-bridge` s6 service manages the browser and ADB forward. Manual restarts race with its health monitoring (10-second intervals).

**Solution**: Don't manually restart the browser. The cdp-bridge service auto-recovers. If you must restart:
```bash
# Let cdp-bridge handle it - just wait
sleep 15

# Or restart the whole service
docker compose restart android
```

#### 4. APK Filename Mismatch

**Problem**: APK exists but has slightly different name (e.g., `WootzAppx86_64.apk` vs `WootzApp-x86_64.apk`).

**Solution**: The `./run` script auto-detects and renames APKs matching the pattern `WootzApp*x86_64*.apk`. Manual fix:
```bash
mv android_world/docker_setup/apks/WootzAppx86_64.apk \
   android_world/docker_setup/apks/WootzApp-x86_64.apk
```

#### 5. Multiple CDP Connections Interfering

**Problem**: Running multiple scripts simultaneously causes CDP timeouts.

**Root Cause**: The browser may only support one active CDP session per tab.

**Solution**: Ensure only one script connects at a time. Close connections properly:
```python
async with CDPClient("http://localhost:9224") as cdp:
    # Use cdp...
    pass  # Connection closed automatically
```

### Running a Single Task

To run the full agent on a single, specific SWE-bench task (e.g., for debugging or evaluation), use the `swe_rl.cli` module.

1.  **Ensure the Android container is running:**
    ```bash
    docker compose ps
    # Make sure android-world is "healthy"
    ```

2.  **Activate the virtual environment and set credentials:**
    The agent requires Google Cloud credentials to run.
    ```bash
    source venv/bin/activate
    export GOOGLE_APPLICATION_CREDENTIALS="secrets/gcp-service-account.json"
    ```

3.  **Run the task:**
    Use the `run` command followed by the task's `instance_id`.
    ```bash
    python -m swe_rl.cli run grommet__grommet-5243
    ```
    The agent will now attempt to solve the task, logging its thoughts and actions. Trajectories and other outputs will be saved to the `output/` directory.

### Network Architecture

The project uses a single Docker network `swe-rl-net` for all containers:

```
┌─────────────────────────────────────────────────────────────┐
│  docker-compose.yml (single source of truth)                │
│                                                             │
│  Networks:                                                  │
│    swe-rl-net:                                              │
│      name: swe-rl-net  ← Explicit name, no prefix           │
│                                                             │
│  Services:                                                  │
│    android:     Android emulator + CDP bridge               │
│                                                             │
│  Test containers (created by Python scripts):               │
│    task-gold-*, task-buggy-*, task-fixed-*                  │
│    (automatically cleaned up by test scripts)               │
└─────────────────────────────────────────────────────────────┘
```

**Note:** The network uses `name: swe-rl-net` to prevent Docker Compose from prefixing it with the project name. This ensures consistency between the compose file and Python scripts that create test containers dynamically.

### Dynamic Container Cleanup

Task containers (gold/buggy/fixed) are created dynamically by Python scripts, not defined in `docker-compose.yml`. To ensure `docker compose down` cleans them up, all dynamic containers include Docker Compose labels:

```python
# Labels added automatically by swe_rl.utils.docker_labels
{
    "com.docker.compose.project": "swe-rl",
    "com.docker.compose.service": "task-gold",  # or task-buggy, task-fixed
    "com.docker.compose.oneoff": "False",
}
```

This means:
- `docker compose down` stops **all** SWE-RL containers (not just those in compose file)
- `./run stop` handles cleanup automatically
- No orphaned containers after crashes or interrupts

**Manual cleanup** (if needed):
```bash
# Remove any orphaned task containers
docker ps -a --filter "name=-gold-" --filter "name=-buggy-" --filter "name=-fixed-" -q | xargs -r docker rm -f
```

### 6. Verify Multi-Signal Rewards

```bash
# Check output screenshots and results
ls -la output/multi_signal_tests/

# View detailed JSON results
cat output/multi_signal_tests/results.json | python -m json.tool
```

**Expected Output:**
```
============================================================
Testing task: real_task2 (MULTI-SIGNAL)
============================================================
Starting GOLD container...
Capturing GOLD signals...
Starting BUGGY container...
Capturing BUGGY signals...
Starting FIXED container (simulating agent fix)...
Capturing FIXED signals...

Computing MULTI-SIGNAL rewards...

Signal                    Buggy      Fixed          Δ
----------------------------------------------------
Visual (SSIM)            0.9655     1.0000    +0.0345
DOM Structure            0.8750     1.0000    +0.1250
Accessibility            0.7500     1.0000    +0.2500
Layout                   0.8403     1.0000    +0.1597
CLS Reward               1.0000     1.0000    +0.0000
LCP Reward               0.9928     0.9904    -0.0024
INP Reward               1.0000     1.0000    +0.0000
Performance              0.9830     0.9826    -0.0004
----------------------------------------------------
TOTAL (new)              0.9284     0.9982    +0.0698
Visual only (old)        0.9655     1.0000    +0.0345

SUCCESS: real_task2 - Fix detected with high confidence!

======================================================================
SUMMARY - MULTI-SIGNAL VS OLD VISUAL-ONLY REWARDS
======================================================================

Task                 Old Δ      New Δ     Status
--------------------------------------------------
real_task1         +0.0123    +0.0224       PASS
real_task2         +0.0345    +0.0698       PASS
real_task3         +0.0142    +0.0113       PASS

Total: 3/3 tasks passed
```

**Key observation**: Multi-signal detected **2x more signal** on task2 because it caught missing DOM elements and broken accessibility that visual-only barely noticed.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_APPLICATION_CREDENTIALS` | `/app/secrets/gcp-service-account.json` | Path to GCP service account JSON (project ID auto-extracted) |
| `CDP_URL` | `http://android:9224` | Chrome DevTools Protocol endpoint |
| `CHROME_DESKTOP_MODE` | `1` | Set to `1` for desktop viewport (1280x720) |
| `DOCKER_NETWORK` | `swe-rl-net` | Docker network for container communication |
| `LOG_LEVEL` | `INFO` | Logging verbosity (DEBUG, INFO, WARNING, ERROR) |

### Configuration File

Create `configs/custom.yaml` to override defaults:

```yaml
llm:
  model: gemini-2.5-pro
  max_tokens: 4096
  temperature: 0.0
  gcp_location: global

cdp:
  url: http://localhost:9224
  desktop_mode: true
  viewport_width: 1280
  viewport_height: 720

environment:
  max_steps: 30
  timeout_seconds: 600
  wait_after_action: 2.0

reward:
  mode: multi_signal  # multi_signal (new) or legacy
  success_threshold: 0.9
  # Multi-signal weights (must sum to 1.0)
  weights:
    visual: 0.30           # SSIM screenshot similarity
    dom_structure: 0.15    # DOM tree comparison
    accessibility: 0.10    # A11y tree comparison
    cls: 0.10              # Cumulative Layout Shift
    lcp: 0.10              # Largest Contentful Paint
    layout_similarity: 0.10 # DOMSnapshot layout
    console_errors: 0.05   # JS error penalty
    inp: 0.05              # Interaction to Next Paint
    performance: 0.05      # Memory/script efficiency

collection:
  output_dir: trajectories
  save_screenshots: true
```

### Reward Modes

| Mode | Formula | Use Case |
|------|---------|----------|
| `multi_signal` | `Σ(weight_i × signal_i)` | **Recommended**: 9 CDP signals |
| `weighted` | `0.5 * test + 0.5 * visual` | Legacy: test + SSIM only |
| `multiplicative` | `test * visual` | Both signals must be high |
| `hierarchical` | `visual if test > 0.9 else 0` | Tests gate visual reward |

**Multi-signal is recommended** because it provides 1.8-2x better bug detection (see comparison above).

---

## Browser Selection

SWE-RL supports multiple browsers for visual reward capture. Currently supported:

| Browser | Package | Status |
|---------|---------|--------|
| **Chrome** (default) | `com.android.chrome` | Fully supported |
| **WootzApp** | `com.wootzapp.web` | Experimental (see notes) |

### Option 1: Environment Variable (Recommended)

Set the `BROWSER` environment variable before starting containers:

```bash
# Use Chrome (default)
BROWSER=chrome docker compose up -d

# Use WootzApp
BROWSER=wootzapp docker compose up -d
```

Or in your `.env` file:

```bash
# .env
BROWSER=chrome
```

### Option 2: Python API

Use the `BrowserManager` class for programmatic control:

```python
from swe_rl.browser import BrowserManager, switch_browser

# Create manager for a specific browser
manager = BrowserManager(browser="chrome")  # or "wootzapp"

# Get CDP client
cdp = await manager.get_cdp_client()

# Check current browser
print(manager.get_browser_info())
# {'browser': 'chrome', 'name': 'Chrome', 'package': 'com.android.chrome', ...}

# Switch browser at runtime
switch_browser("wootzapp")
```

### Option 3: Manual Switching

For debugging or manual testing:

```bash
# Switch to Chrome
docker exec android-world bash -c '
adb shell am force-stop com.wootzapp.web
adb shell am start -n com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity -d about:blank
sleep 3
adb forward --remove-all
adb forward tcp:9222 localabstract:chrome_devtools_remote
'

# Switch to WootzApp
docker exec android-world bash -c '
adb shell am force-stop com.android.chrome
adb shell dumpsys deviceidle whitelist +com.wootzapp.web
adb shell am start -n com.wootzapp.web/com.google.android.apps.chrome.Main -d about:blank
sleep 3
adb forward --remove-all
adb forward tcp:9222 localabstract:chrome_devtools_remote
'
```

### Verify Current Browser

```bash
# Check which browser is connected via CDP
curl -s http://localhost:9224/json/version | grep -E "Android-Package|Browser"

# Chrome output:
#   "Android-Package": "com.android.chrome",
#   "Browser": "Chrome/109.0.5414.123",

# WootzApp output:
#   "Android-Package": "com.wootzapp.web",
#   "Browser": "Chrome/127.0.6498.0",
```

### WootzApp Notes

WootzApp is an experimental browser with some specific requirements:

1. **Network access**: WootzApp requires being added to the Android deviceidle whitelist:
   ```bash
   adb shell dumpsys deviceidle whitelist +com.wootzapp.web
   ```

2. **Custom CDP socket**: WootzApp supports custom socket names via `--remote-debugging-socket-name`. Configure via `CDP_SOCKET_NAME` environment variable (default: `wootzapp_world_devtools`).

3. **Critical gotcha - Command line file path**: Both Chrome and WootzApp read flags from the **same file**:
   ```
   /data/local/tmp/chrome-command-line
   ```

   WootzApp does NOT use `/data/local/tmp/wootzapp-command-line`. This was discovered by extracting strings from the APK - the constant `COMMAND_LINE_FILE = "chrome-command-line"` is inherited from Chromium.

   The command-line file format must start with an underscore:
   ```bash
   echo '_ --enable-remote-debugging --remote-debugging-socket-name=wootzapp_world_devtools' > /data/local/tmp/chrome-command-line
   chmod 666 /data/local/tmp/chrome-command-line
   ```

4. **Emulator requirement**: The emulator must be `userdebug` build type for command-line flags to be read. Check with:
   ```bash
   adb shell getprop ro.build.type  # Should return "userdebug"
   ```

---

## Development Guide

### Project Structure

```
SWE-RL/
├── docker-compose.yml              # Container orchestration
├── Dockerfile.agent                # Agent container image
├── pyproject.toml                  # Python package configuration
├── README.md                       # This file
│
├── swe_rl/                         # Main Python package
│   ├── agent/
│   │   └── codeact_agent.py        # Gemini-powered ReAct agent
│   ├── browser/
│   │   ├── cdp_client.py           # Chrome DevTools Protocol client
│   │   ├── web_vitals.py           # Core Web Vitals JS injection
│   │   └── browser_manager.py      # Multi-browser switching (Chrome/WootzApp)
│   ├── env/
│   │   └── swe_bench_visual.py     # RL environment (Gym-style)
│   ├── rewards/                    # Multi-signal reward modules
│   │   ├── visual.py               # SSIM screenshot similarity
│   │   ├── dom.py                  # DOM tree comparison
│   │   ├── accessibility.py        # A11y tree comparison
│   │   ├── console.py              # Console error tracking
│   │   ├── web_vitals.py           # CLS/LCP/INP scoring
│   │   ├── layout.py               # DOMSnapshot layout comparison
│   │   ├── performance.py          # Performance.getMetrics analysis
│   │   └── composite.py            # Multi-signal reward aggregation
│   ├── tasks/
│   │   ├── task.py                 # Task dataclass
│   │   ├── swebench_loader.py      # HuggingFace dataset loader
│   │   └── docker_builder.py       # Dynamic image generation
│   ├── runtime/
│   │   └── sandbox.py              # Docker container management
│   ├── collection/
│   │   └── trajectory.py           # Trajectory data structures
│   ├── config.py                   # Configuration management
│   └── cli.py                      # Command-line interface
│
├── scripts/                        # Development and testing scripts
│   ├── test_real_tasks_multi_signal.py  # Multi-signal rewards test
│   ├── test_real_tasks.py          # Visual-only test (legacy)
│   ├── test_reward_signals.py      # Individual signal validation
│   ├── test_visual_reward.py       # SSIM validation
│   ├── test_cdp_screenshot.py      # CDP connection test
│   └── test_tasks/                 # Example task containers
│       ├── real_task1/             # CSS color bug
│       ├── real_task2/             # Button visibility bug
│       └── real_task3/             # JavaScript sorting bug
│
├── android_world/                  # Android emulator infrastructure
│   ├── Dockerfile                  # Emulator image
│   └── docker_setup/
│       └── s6/                     # Service supervision scripts
│
├── configs/                        # Configuration files
│   └── default.yaml
│
└── prime_environments/             # Extended benchmark suite (90+)
```

### Running Tests

```bash
# Test CDP connection
docker compose run agent python -m scripts.test_cdp_screenshot

# Test visual reward computation
docker compose run agent python -m scripts.test_visual_reward

# Test full pipeline with real tasks
docker compose run agent python -m scripts.test_real_tasks

# Run unit tests
docker compose run agent pytest tests/
```

### Debugging

```bash
# Check container status
docker compose ps

# View Android emulator logs
docker logs android-world 2>&1 | tail -100

# Test CDP endpoint directly
curl -s -H "Host: localhost" http://localhost:9224/json/version

# Interactive shell in agent container
docker compose run agent bash

# Restart Chrome in emulator
docker exec android-world adb shell am force-stop com.android.chrome
docker exec android-world adb shell am start -n com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity

# Re-establish CDP bridge
docker exec android-world adb forward tcp:9222 localabstract:chrome_devtools_remote
```

### Adding New Tasks

1. **Create task directory:**
```bash
mkdir -p scripts/test_tasks/my_task
cd scripts/test_tasks/my_task
```

2. **Create Dockerfile (buggy version):**
```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package.json .
RUN npm install
COPY index.html .
COPY src/buggy/app.js .
EXPOSE 3000
CMD ["npm", "run", "dev"]
```

3. **Create Dockerfile.gold (fixed version):**
```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package.json .
RUN npm install
COPY index.html .
COPY src/gold/app.js .
EXPOSE 3000
CMD ["npm", "run", "dev"]
```

4. **Create source files with bug and fix**

5. **Add to test harness in `scripts/test_real_tasks.py`**

### Key APIs

**SWEBenchVisualEnv (Gym-style interface):**
```python
from swe_rl.env.swe_bench_visual import SWEBenchVisualEnv
from swe_rl.tasks.swebench_loader import SWEBenchMultimodalLoader

# Load a task
loader = SWEBenchMultimodalLoader()
task = loader.get_task("chartjs__Chart.js-8650")

# Create environment
async with SWEBenchVisualEnv() as env:
    # Reset with task
    obs = await env.reset(task)

    # Agent loop
    while not done:
        action = agent.act(obs)
        obs, reward, done, info = await env.step(action)

        # reward includes visual_reward in info
        print(f"Visual reward: {info['visual_reward']:.4f}")
```

**CDPClient (browser automation):**
```python
from swe_rl.browser.cdp_client import CDPClient

async with CDPClient("http://localhost:9224") as cdp:
    await cdp.set_desktop_mode(width=1280, height=720)
    await cdp.navigate("http://task-container:3000/")
    screenshot_b64 = await cdp.capture_screenshot()
```

**Multi-Signal Reward (recommended):**
```python
from swe_rl.rewards import (
    compute_screenshot_similarity,
    compute_dom_similarity, capture_dom_tree,
    compute_accessibility_similarity, capture_accessibility_tree,
    compute_layout_reward,
    capture_performance_metrics, compute_performance_reward,
    compute_multi_signal_reward,
)
from swe_rl.browser import inject_vitals_observer, get_web_vitals

# Capture all signals
dom = await capture_dom_tree(cdp)
ax = await capture_accessibility_tree(cdp)
perf = await capture_performance_metrics(cdp)
await inject_vitals_observer(cdp)
vitals = await get_web_vitals(cdp)

# Compute multi-signal reward
reward = compute_multi_signal_reward(
    visual=compute_screenshot_similarity(gold_screenshot, current_screenshot),
    dom_structure=compute_dom_similarity(gold_dom, dom),
    accessibility=compute_accessibility_similarity(gold_ax, ax),
    cls=1.0 - min(vitals.cls, 0.25) / 0.25,  # CLS penalty
    lcp=max(0, 1.0 - vitals.lcp / 4000),      # LCP reward
    performance=compute_performance_reward(perf).total,
)
print(f"Total: {reward.total:.4f}, Issues: {reward.issues}")
```

**Visual-Only Reward (legacy):**
```python
from swe_rl.rewards.visual import compute_screenshot_similarity

similarity = compute_screenshot_similarity(gold_b64, current_b64)
# Returns 0.0 (completely different) to 1.0 (identical)
```

---

## Research Context

### Integration with Prime Environments

SWE-RL is built on [Prime Environments](https://github.com/PrimeIntellect-ai/prime-environments), a unified framework for RL environment design. This provides:

- **Standardized interfaces** across 90+ benchmarks
- **Automated evaluation** infrastructure
- **Multi-turn, tool-based** agent support
- **Distributed training** compatibility

### AndroidWorld Benchmark

The Android emulator infrastructure leverages Google Research's [AndroidWorld](https://github.com/google-research/android_world):

- 116 hand-crafted tasks across 20 real Android apps
- Dynamic task instantiation with millions of variations
- Durable reward signals for reliable evaluation

### SWE-bench Multimodal Dataset

Tasks are sourced from [SWE-bench Multimodal](https://www.swebench.com/multimodal):

- **617 real GitHub issues** from 17 JavaScript repositories
- **Visual artifacts** (screenshots) for before/after comparison
- **Ground-truth patches** from actual bug fixes
- **HuggingFace integration** for easy loading

---

## Known Limitations

### ChromiumRL Process Isolation
**Issue:** `ChromiumRL.getCompositorLayers` sometimes returned empty data because Chrome spawns new renderer processes on navigation.
**Fix:** We implemented a "Renderer Warmup" pattern in `SWEBenchVisualEnv`. The system now navigates to the page *first*, waits for the renderer to initialize, and *then* enables the ChromiumRL hooks.

### Large File Edits
**Issue:** The `edit` action may fail for very large files (>32KB) because the LLM output exceeds token limits, resulting in malformed JSON.
**Workaround:** The agent should perform smaller, targeted edits or use `sed`/`patch` commands via `exec` for large refactors.

---

## ChromiumRL: Now Implemented

> **"Your Competitive Advantage: Custom ChromiumRL CDP domain provides signals competitors cannot access."**

### Status: AVAILABLE ✓

ChromiumRL is now compiled into WootzApp and verified working. The `./run` script automatically detects and validates ChromiumRL:

```
  ------------------------------------------------------------------
  CHROMIUMRL CUSTOM CDP DOMAIN
  ------------------------------------------------------------------

  * ChromiumRL: AVAILABLE
    Session ID: 13025.2
    Commands: enable, disable, getTouchTraces, getLayoutTimings,
              getCLSAttribution, getCompositorLayers, captureInteraction
    Events: layoutShiftDetected, touchInteractionCompleted, layerTreeChanged

  ------------------------------------------------------------------
  ChromiumRL provides deep browser instrumentation for RL training
  that is NOT available in standard Chrome/Chromium.
  (Note: Custom domains don't appear in Schema.getDomains)
  ------------------------------------------------------------------
```

### Available Commands

| Command | Parameters | Returns | Purpose |
|---------|------------|---------|---------|
| `ChromiumRL.enable` | `captureTouchTraces`, `captureLayoutTimings`, `captureCLSAttribution`, `captureCompositorLayers` | `sessionId` | Enable tracing |
| `ChromiumRL.disable` | - | - | Disable tracing |
| `ChromiumRL.getTouchTraces` | `rootNodeId?`, `startTime?`, `endTime?` | Touch event traces | Interaction fidelity |
| `ChromiumRL.getLayoutTimings` | `frameId`, `thresholdMs?`, `includeZeroTime?` | Per-element layout | Layout performance |
| `ChromiumRL.getCLSAttribution` | `minShiftScore?` | CLS attribution | Layout shift root cause |
| `ChromiumRL.getCompositorLayers` | `includePaintInfo?`, `includeTransforms?` | GPU layer info | Rendering efficiency |
| `ChromiumRL.captureInteraction` | `interactionType`, `targetNodeId`, `captureDurationMs?` | Interaction signals | Touch/click capture |

### Usage Example

```python
from swe_rl.rewards import (
    verify_chromiumrl_available,
    enable_chromiumrl_tracing,
    disable_chromiumrl_tracing,
    collect_all_chromiumrl_signals,
    compute_chromiumrl_reward,
)

# Verify ChromiumRL is available (fail fast)
await verify_chromiumrl_available(cdp)

# Enable tracing
session_id = await enable_chromiumrl_tracing(
    cdp,
    capture_touch_traces=True,
    capture_layout_timings=True,
    capture_cls_attribution=True,
    capture_compositor_layers=True,
)

# Navigate and interact
await cdp.navigate("http://localhost:3000/")

# Collect signals
frame_id = await get_main_frame_id(cdp)
signals = await collect_all_chromiumrl_signals(cdp, frame_id)

# Compute reward
reward = compute_chromiumrl_reward(before_signals, after_signals)
print(f"Layout timing: {reward.layout_timing:+.3f}")
print(f"CLS attribution: {reward.cls_attribution:+.3f}")
print(f"Compositor: {reward.compositor:+.3f}")
print(f"TOTAL: {reward.total:+.3f}")

# Disable tracing
await disable_chromiumrl_tracing(cdp)
```

### The Limitation of Standard Tools

Current browser automation tools (Puppeteer, Playwright, Selenium) use Chrome DevTools Protocol (CDP), but only access **~5% of the browser's rendering state**. They can capture screenshots and query the DOM, but cannot access:

- **Layout tree**: Full bounding boxes, overflow state, clipping regions
- **Paint operations**: Display lists, paint chunks, invalidation data
- **Compositing decisions**: GPU layer structure, compositing reasons
- **Structural diffs**: Element-level change detection between states

This means competitors are limited to **pixel-based comparison** (SSIM), which is:
- Noisy (sensitive to anti-aliasing, fonts, timing)
- Opaque (can't explain *why* something is wrong)
- Coarse (similar vs different, no granularity)

### ChromiumRL: Exposing the Other 95%

ChromiumRL is a custom Chromium fork that adds **5 new CDP domains** exposing internal Blink rendering state:

| Domain | What It Exposes |
|--------|-----------------|
| `LayoutState` | Full layout tree with bounding boxes, overflow, visibility, scroll state |
| `PaintState` | Display list operations, paint chunks, invalidation regions |
| `CompositeState` | GPU layer tree, compositing reasons, texture allocations |
| `RenderDiff` | Structural diff between snapshots (elements added/removed/moved) |
| `SemanticValidation` | Layout correctness issues (clipping, truncation, overlap) |

### Why This Matters for RL

**Current reward (SSIM-only):**
```python
reward = ssim(gold_screenshot, current_screenshot)  # Single noisy float
```

**ChromiumRL reward (multi-signal):**
```python
reward = ChromiumRLReward(
    layout=0.95,      # Layout tree similarity
    elements=0.88,    # Per-element correctness
    semantic=1.0,     # No validation issues
    visual=0.97,      # SSIM as verification

    # INTERPRETABLE FEEDBACK
    issues=[
        "Element #chart-container clipped by 15px on right",
        "Text in #tooltip truncated (expected 'Value: 100' got 'Value: 1...')",
    ]
)
```

### Competitive Moat

| Capability | Standard CDP | Puppeteer/Playwright | **ChromiumRL** |
|------------|--------------|---------------------|----------------|
| Screenshot | Yes | Yes | Yes |
| DOM tree | Yes | Yes | Yes |
| **Layout tree** | No | No | **Yes** |
| **Overflow detection** | No | No | **Yes** |
| **Clipping detection** | No | No | **Yes** |
| **Paint operations** | No | No | **Yes** |
| **Structural diff** | No | No | **Yes** |
| **Semantic validation** | No | No | **Yes** |
| **Interpretable feedback** | No | No | **Yes** |

**Key insight**: These signals are **impossible to access without a Chromium fork**. Competitors using standard CDP will never have access to layout tree internals, paint operations, or compositing decisions.

### Implementation Roadmap

**Phase 1: Enhanced Standard CDP** (Now)
- Maximize existing CDP: `DOM.getBoxModel()`, `CSS.getComputedStyleForNode()`
- JavaScript instrumentation: ResizeObserver, IntersectionObserver
- DOM-based structural comparison

**Phase 2: ChromiumRL Fork** (Next)
- Fork chromium/chromium
- Implement custom CDP domains in Blink inspector
- Hook into LayoutNG, PaintController, PaintArtifactCompositor
- Build ChromiumRL Docker image

**Phase 3: Advanced Rewards** (Future)
- Train reward models on ChromiumRL signals
- Semantic validation rule engine
- Curriculum learning based on issue complexity

### Technical Architecture

ChromiumRL hooks into Blink's rendering pipeline:

```
DOM Tree --> Style --> Layout (LayoutNG) --> Pre-Paint --> Paint --> Composite
                             |                   |           |
                        LayoutState          PaintState  CompositeState
                             |                   |           |
                       +------------------------------------------+
                       |            RenderDiff Domain             |
                       |    (Structural comparison to gold)       |
                       +------------------------------------------+
                                          |
                       +------------------------------------------+
                       |       SemanticValidation Domain          |
                       |    (Clipping, truncation, overlap)       |
                       +------------------------------------------+
```

**Key C++ Classes to Hook Into:**

```cpp
// LAYOUT - third_party/blink/renderer/core/layout/
class LayoutBox : public LayoutObject {
  LayoutRect ContentBoxRect();      // Content area
  LayoutRect PaddingBoxRect();      // Content + padding
  LayoutRect BorderBoxRect();       // Content + padding + border
  LayoutRect OverflowClipRect();    // Clipping region
  bool HasOverflowClip() const;     // Is content clipped?
};

// PAINT - third_party/blink/renderer/core/paint/
class PaintController {
  DisplayItemList& GetDisplayItemList();  // All paint operations
  Vector<PaintChunk>& GetPaintChunks();   // Grouped by properties
};

// COMPOSITING - cc/layers/
class Layer {
  CompositingReasons GetCompositingReasons();  // Why GPU-layered
  gfx::Transform GetTargetTransform();
  float Opacity();
};
```

**CDP Protocol Definition (PDL):**

```
domain LayoutState
  command getLayoutTree
    returns
      array of LayoutNode nodes
      integer rootNodeId

  command detectOverflow
    returns
      array of OverflowInfo overflows

  type LayoutNode
    integer nodeId
    Rectangle contentBox
    Rectangle borderBox
    boolean isOverflowing
    boolean isClipped
    Rectangle clipRect optional
```

The custom domains are implemented as CDP agents in `third_party/blink/renderer/core/inspector/`, exposing internal data structures via JSON over WebSocket.

---

## Citation

If you use SWE-RL in your research, please cite:

```bibtex
@software{swe-rl,
  title = {SWE-RL: Visual Reinforcement Learning for Code Fixing},
  author = {SWE-RL Team},
  year = {2025},
  url = {https://github.com/your-org/swe-rl}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- [SWE-bench](https://www.swebench.com/) team for the benchmark infrastructure
- [Google Research](https://github.com/google-research/android_world) for AndroidWorld
- [Prime Intellect](https://github.com/PrimeIntellect-ai/prime-environments) for the environments framework
- [Google Cloud](https://cloud.google.com/vertex-ai) for Gemini API via Vertex AI
- The open-source maintainers of Chart.js, D3, React, and other frontend libraries
