# SkyRL: Multi-Signal Reward Training for Code Fixing Agents

## What This Project Is

SkyRL is a research infrastructure for training AI agents to fix real-world software bugs using reinforcement learning. Unlike traditional approaches that rely solely on test outcomes (pass/fail), SkyRL collects **multiple reward signals** from a real browser environment, enabling richer feedback for RL training.

The system evaluates agent-generated patches on [SWE-bench](https://www.swebench.com/) tasks—real GitHub issues from popular Python projects like Django, Flask, and Sphinx—where the agent must understand the bug, navigate the codebase, and produce a working fix.

---

## Project Goals

### 1. Multi-Signal Rewards for Better RL Training

Traditional code-fixing benchmarks provide binary rewards: tests pass or fail. This sparse signal makes RL training difficult—the agent gets no feedback on *how close* it was to a solution.

SkyRL addresses this by collecting **5 complementary reward signals**:

| Signal | Weight | What It Measures | Why It Matters |
|--------|--------|------------------|----------------|
| **Visual** | 10% | Screenshot similarity (SSIM) | Catches UI regressions invisible to tests |
| **Semantic** | 28% | Accessibility tree comparison | Validates DOM structure, not just pixels |
| **ChromiumRL** | 14% | Browser performance metrics | Detects performance regressions |
| **Patch Similarity** | 28% | Code diff to gold patch | Rewards partial progress toward solution |
| **Test** | 20% | FAIL_TO_PASS test results | Ground truth correctness |

This multi-signal approach provides:
- **Dense rewards**: Agent gets feedback even when tests fail
- **Diverse objectives**: Prevents reward hacking on single metrics
- **Real-world alignment**: Visual/performance signals catch issues tests miss

### 2. Real Browser Environment, Not Simulation

Many benchmarks simulate browser behavior or mock DOM interactions. SkyRL uses a **real Android browser (WootzApp)** running in an emulator, accessed via Chrome DevTools Protocol (CDP).

Why this matters:
- **Authentic signals**: Real rendering, real layout, real performance metrics
- **No simulation gap**: What we measure is what users experience
- **ChromiumRL integration**: Custom CDP domain exposes internal browser metrics (CLS, compositor state, layout timing)

### 3. Reproducible, Isolated Execution

Every evaluation runs in Docker containers with:
- Fresh emulator state per task (no accumulated browser state)
- Isolated task environments (each SWE-bench task has its own container)
- Deterministic builds (same results on any machine)

---

## Architecture

### High-Level Design

```
Host Machine
└── ./scripts/run_all_tasks.sh (ONLY host entry point)
    │
    └── docker compose
        │
        ├── ray-worker container
        │   ├── Gemini LLM client (agent reasoning)
        │   ├── Reward collector (5 signals)
        │   └── Docker client (spawns sibling containers)
        │
        ├── android-world container
        │   ├── Android emulator (x86_64)
        │   ├── WootzApp browser
        │   ├── CDP proxy (port 9224)
        │   └── ChromiumRL instrumentation
        │
        └── task containers (spawned per-task)
            ├── SWE-bench repository checkout
            ├── Web server (Django/Flask/etc on port 8000)
            └── Test harness
```

### Why This Architecture?

#### Decision 1: Pure Docker Execution

**Choice**: All code runs in containers. The host only runs shell scripts that invoke `docker compose`.

**Rationale**:
- **Reproducibility**: Eliminates "works on my machine" failures. The container is the ground truth.
- **CI/CD ready**: No special host setup required. Works in GitHub Actions, Jenkins, etc.
- **Isolation**: Host Python version, installed packages, and system state cannot affect results.
- **Security**: Task containers run untrusted code (from SWE-bench repos). Docker provides sandboxing.

**Trade-off accepted**: Slightly slower iteration (must rebuild container after code changes). Mitigated by optimized Dockerfile layer ordering.

#### Decision 2: Emulator Restart Between Tasks

**Choice**: The Android emulator container is stopped and restarted between every task.

**Rationale**:
- **Clean state**: WootzApp accumulates browser state (tabs, memory, cached resources). Heavy pages leave the browser sluggish.
- **Reliable CDP**: Long-running emulators develop stale CDP connections, causing `Page.enable` timeouts.
- **Debugging cost**: Time spent debugging state accumulation issues exceeds emulator restart time.

**Trade-off accepted**: ~60-90 seconds startup time per task. Acceptable for correctness guarantee.

#### Decision 3: Sibling Container Pattern

**Choice**: The ray-worker container spawns task containers as siblings (via mounted Docker socket), not as children.

**Rationale**:
- **Network isolation**: Task containers join a shared Docker network, enabling direct HTTP communication with android-world.
- **Resource management**: Task containers can be independently stopped/removed without affecting ray-worker.
- **Parallelization ready**: Future multi-worker setup can spawn many task containers concurrently.

**Alternative rejected**: Docker-in-Docker (DinD) adds complexity and has known issues with storage drivers.

#### Decision 4: Gemini via Vertex AI (No Other LLMs)

**Choice**: The agent uses Google Gemini exclusively, accessed through Vertex AI with service account authentication.

**Rationale**:
- **Cost efficiency**: Gemini via Vertex AI is significantly cheaper than alternatives for high-volume RL training.
- **Reproducibility**: Single model ensures consistent behavior across experiments.
- **No API keys**: Service account JSON is more secure than API keys in environment variables.
- **GCP integration**: Future scaling on GCP (GKE, Cloud Run) is simplified.

**Enforcement**: Agent code fails immediately if Gemini credentials are missing. No fallback to other LLMs.

#### Decision 5: Vendored OpenEnv Interface

**Choice**: We vendor a minimal `BaseTextEnv` interface rather than depending on the full SkyRL package.

**Rationale**:
- **Dependency isolation**: SkyRL has heavy dependencies (Ray, transformers, etc.) that conflict with our stack.
- **Stability**: External package updates cannot break our environment interface.
- **Simplicity**: We only need the abstract base class, not the full framework.

**Interface**:
```python
class BaseTextEnv(ABC):
    def init(self, problem_statement: str) -> Tuple[str, Dict[str, Any]]: ...
    def step(self, action: str) -> BaseTextEnvStepOutput: ...
    def close(self): ...
```

---

## Data Flow

```
1. Script loads SWE-bench task metadata
   └── instance_id, problem_statement, gold_patch, FAIL_TO_PASS tests

2. Task container starts
   └── Checks out repo at correct commit
   └── Starts web server (if applicable)

3. Agent loop begins
   └── Gemini receives: system prompt + problem statement + observations
   └── Gemini returns: thought + action (bash/edit/submit)
   └── Environment executes action, returns observation
   └── Repeat until submit or max_turns

4. Reward collection (after submit)
   ├── Visual: Screenshot task page, compare SSIM to baseline
   ├── Semantic: Extract accessibility tree, compare structure
   ├── ChromiumRL: Query CDP for layout/compositor metrics
   ├── Patch: Diff agent patch vs gold patch
   └── Test: Run FAIL_TO_PASS tests, check resolution

5. Results aggregated
   └── Per-attempt rewards stored in output/summary.json
   └── Best-of-K selection for final result
```

---

## Key Files

| File | Purpose |
|------|---------|
| `scripts/run_all_tasks.sh` | Main entry point. Pre-flight checks, orchestrates Docker. |
| `Dockerfile.ray-worker` | Ray worker image with Docker client, optimized layer caching. |
| `docker-compose.ray.yml` | Service definitions for ray-worker, android-world. |
| `swe_rl/openhands/agent.py` | Gemini-based agent with tool use. |
| `swe_rl/openhands/evaluator.py` | Best-of-K orchestrator, manages attempts. |
| `swe_rl/openhands/reward_collector.py` | Multi-signal reward computation. |
| `swe_rl/skyrl/env/base_text_env.py` | Vendored OpenEnv interface. |
| `swe_rl/skyrl/env/openenv_wrapper.py` | `SWEBenchOpenEnv` implementing BaseTextEnv. |

---

## Running the System

### Prerequisites

```bash
# 1. GCP service account with Vertex AI access
cp /path/to/gcp-service-account.json secrets/

# 2. WootzApp APK (custom Chromium build with ChromiumRL)
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
```

### Running SWE-bench Tasks

SWE-bench tasks are real GitHub issues from Python projects (Django, Flask, Sphinx, etc.). The agent must understand the bug, navigate the codebase, and produce a working patch.

```bash
# Build SWE-bench task directories (first time only)
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    swe-rl build swebench --limit 10

# Run a single SWE-bench task
./scripts/run_all_tasks.sh --task django__django-10914

# Run multiple SWE-bench tasks
./scripts/run_all_tasks.sh --limit 5
```

**Rewards collected for SWE-bench:**
- Visual (SSIM): Screenshot comparison
- Semantic: Accessibility tree diff
- ChromiumRL: Browser performance metrics
- Patch Similarity: Code diff to gold patch
- Test: FAIL_TO_PASS test results (primary signal)

---

### Running Design2Code Tasks

Design2Code tasks require the agent to generate HTML/CSS from a webpage screenshot. No tests are involved - rewards are based on visual similarity to the reference.

```bash
# Build Design2Code task directories (first time only)
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    swe-rl build design2code --limit 10

# Run a single Design2Code task
./scripts/run_all_tasks.sh --task design2code_0001

# Run with official Design2Code evaluation (requires reference HTML)
./scripts/run_all_tasks.sh --task design2code_0001 --design2code-official
```

**Rewards collected for Design2Code:**
- Visual (SSIM): Screenshot comparison to reference
- Semantic: Accessibility tree structure
- ChromiumRL: Browser performance metrics
- Ground Truth: CLIP similarity, text/block/color matching (primary signal)

---

### Both Task Types: Same Infrastructure

Both SWE-bench and Design2Code use the **same infrastructure**:
- Same `run_all_tasks.sh` script
- Same Android emulator (android-world with WootzApp)
- Same ray-worker container
- Same reward collection pipeline

The routing happens automatically based on task type:

| Aspect | SWE-bench | Design2Code |
|--------|-----------|-------------|
| Task ID pattern | `django__django-10914` | `design2code_0001` |
| Agent method | `agent.solve()` (OpenHands) | `agent.solve_design2code()` (Gemini Vision) |
| Reward collector | `collect()` | `collect_design2code()` |
| Primary reward | Test pass rate (40%) | Ground truth metrics (40%) |
| Requires tests | Yes (FAIL_TO_PASS) | No |
| Requires reference image | No | Yes |

---

### Quick Reference

```bash
# SWE-bench workflow
swe-rl build swebench --limit N          # Create task directories
./scripts/run_all_tasks.sh --task <id>   # Run single task

# Design2Code workflow
swe-rl build design2code --limit N       # Create task directories
./scripts/run_all_tasks.sh --task <id>   # Run single task

# Common options
./scripts/run_all_tasks.sh --force-rebuild      # Rebuild container
./scripts/run_all_tasks.sh --skip-visual        # Skip visual rewards (no emulator)
./scripts/run_all_tasks.sh --design2code-official  # Run official D2C eval
```

### Pre-Flight Checks

The script automatically verifies:
1. Docker daemon is running
2. Gemini credentials exist and are valid JSON with `project_id`
3. Container builds successfully

```
[INFO] Step 0: Pre-flight checks...
[OK] Docker OK
[OK] Gemini credentials OK (project: my-gcp-project)
```

---

## Current Results

| Task | Status | Visual | Semantic | ChromiumRL | Combined |
|------|--------|--------|----------|------------|----------|
| django__django-10880 | RESOLVED | 0.998 | 1.000 | 0.200 | 0.680 |

All 5 reward signals collecting successfully. Model: `gemini-2.0-flash` via Vertex AI.

---

## Design2Code Integration

### What is Design2Code?

Design2Code is a benchmark for evaluating vision-language models on **screenshot-to-code generation**. Given a webpage screenshot, the model must generate HTML/CSS that recreates the visual appearance.

**Dataset**: [SALT-NLP/Design2Code](https://huggingface.co/datasets/SALT-NLP/Design2Code) on HuggingFace (484 webpages)

**Why integrate with SkyRL?** Design2Code provides a clean testbed for validating that our CDP-based ChromiumRL rewards correlate with (and potentially outperform) traditional visual-only metrics like CLIP and SSIM. This is the proof point for model labs.

### How It Works

```
1. Build Phase: Download screenshots from HuggingFace
   └── swe-rl build design2code --limit 10
   └── Creates tasks/design2code_XXXX/ directories

2. Execute Phase: Generate HTML and collect rewards
   └── ./scripts/run_all_tasks.sh --task design2code_0001
   └── Agent (Gemini) generates HTML from screenshot
   └── HTML rendered in WootzApp at 1280x720 viewport
   └── CDP signals collected (ChromiumRL)
   └── Compare to reference screenshot (SSIM, CLIP)

3. Analysis Phase: Compare ChromiumRL vs baseline metrics
   └── python scripts/compare_chromiumrl_versions.py --baseline v1 --current-dir output/
```

### Code Structure

| File | Purpose |
|------|---------|
| `swe_rl/tasks/builders/design2code.py` | Loads HuggingFace dataset, creates task directories |
| `swe_rl/rewards/ground_truth.py` | SSIM, CLIP, block/text/color matching |
| `swe_rl/rewards/design2code_eval.py` | Official Design2Code eval via Docker container |
| `swe_rl/rewards/chromiumrl.py` | CDP signal extraction and scoring |
| `swe_rl/openhands/reward_collector.py` | Orchestrates all reward collection |
| `docker/design2code-eval/` | Docker image for official D2C metrics |
| `baselines/chromiumrl_v1_baseline.json` | Baseline metrics for comparison |
| `scripts/compare_chromiumrl_versions.py` | Compare ChromiumRL versions |
| `CHROMIUMRL_BENCHMARK_REPORT.md` | Detailed benchmark analysis |

### ChromiumRL Signals (10 Total)

The ChromiumRL reward combines multiple browser-engine signals:

**Original Signals (4):**
| Signal | What It Measures | Typical Range |
|--------|------------------|---------------|
| `layout_timing` | Layout computation time | 0.8-1.0 (often saturated) |
| `cls_attribution` | Cumulative Layout Shift | 0.9-1.0 (often saturated) |
| `compositor` | GPU compositing efficiency | 0.5-1.0 (discriminative) |
| `touch_fidelity` | Touch target responsiveness | 1.0 (often saturated) |

**NEW Granular Signals (5, added 2026-01-09):**
| Signal | What It Measures | Threshold Range | Why Added |
|--------|------------------|-----------------|-----------|
| `paint_time` | Paint efficiency | 0-100ms | Finer granularity than layout_timing |
| `style_recalc` | Style recalc cost | 0-50ms | Captures CSS complexity |
| `layer_count` | Compositor layers | 5-30 layers | Detects over-compositing |
| `gpu_memory` | GPU memory usage | 10-100MB | **Highly discriminative** |
| `lcp` | Largest Contentful Paint | 1-4s | Google Core Web Vital |

**Key Finding**: `gpu_memory` is the most discriminative signal, showing high variance (0.27-1.0) where visual-only metrics provide no gradient.

### Running Design2Code Tasks

```bash
# Build tasks from HuggingFace (first time only)
docker compose -f docker-compose.ray.yml --profile standalone run ray-worker \
    swe-rl build design2code --limit 10

# Run single task with official comparison
./scripts/run_all_tasks.sh --task design2code_0001 --design2code-official

# Run benchmark and compare to baseline
./scripts/run_chromiumrl_benchmark.sh --samples 5
```

### Sample Output

```
================================================================================
INSTANCE: design2code_0001 | Attempt 1 | Temperature: 0.0
================================================================================

REWARD BREAKDOWN:
-----------------
[OK] Visual (SSIM):           0.8406
[OK] ChromiumRL:
      layout_timing:         1.0000
      cls_attribution:       1.0000
      compositor:            1.0000
      touch_fidelity:        1.0000
      paint_time:            1.0000 (raw: 0.0ms)
      style_recalc:          1.0000 (raw: 0.0ms)
      layer_count:           0.9600 (raw: 6)
      gpu_memory:            0.2775 (raw: 75MB)    <-- HIGH VARIANCE
      lcp:                   1.0000 (raw: 0ms)
      TOTAL:                 0.9237
[OK] Ground Truth:
      ssim:                  0.8406
      clip:                  0.8688
      COMBINED:              0.7971

COMBINED REWARD:             0.8617
STATUS:                      ALL REWARDS GENERATED OK
```

---

## Design2Code: Gotchas and Fixes

This section documents issues encountered during Design2Code integration and their solutions. Written for AI assistants working on this codebase.

### Gotcha 1: CLIP Score Was Placeholder (0.5)

**Symptom**: All tasks showed CLIP = 0.5 regardless of visual similarity.

**Root Cause**: The `compute_clip_similarity()` function used `transformers` library which wasn't installed, falling back to returning 0.5.

**Fix**: Replaced with `open-clip-torch` which is lighter and more reliable:
```python
# Before (broken)
from transformers import CLIPProcessor, CLIPModel  # ImportError

# After (working)
import open_clip
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
```

**File**: `swe_rl/rewards/ground_truth.py`

**Lesson**: Always check fallback return values. A function returning a constant is suspicious.

---

### Gotcha 2: SSIM Mismatch with Official Design2Code

**Symptom**: Our SSIM was consistently ~7% lower than official Design2Code SSIM.

**Root Cause**: Different viewport sizes. Official D2C uses 1280x720; we were using the Android emulator's native resolution.

**Fix**:
1. Set viewport to 1280x720 before screenshot capture via CDP
2. Resize reference image to 1280x720 for fair comparison

```python
# In reward_collector.py
await self._cdp.set_desktop_mode(width=1280, height=720)

# In ground_truth.py
ref_img = ref_img.resize((1280, 720), Image.LANCZOS)
gen_img = gen_img.resize((1280, 720), Image.LANCZOS)
```

**Lesson**: When comparing to external benchmarks, match their exact methodology (viewport, resize algorithm, etc.).

---

### Gotcha 3: ChromiumRL Signals Saturated at 1.0

**Symptom**: 3 of 4 original ChromiumRL signals showed no variance (always 1.0).

**Root Cause**: Threshold values were too lenient. Simple HTML pages easily passed all thresholds.

**Fix**: Added 5 new granular signals with finer thresholds:
- `paint_time`: 0-100ms range (was combined in layout_timing)
- `style_recalc`: 0-50ms range
- `layer_count`: 5-30 layers (linear scoring)
- `gpu_memory`: 10-100MB range (most discriminative)
- `lcp`: 1-4s range (Google Core Web Vital thresholds)

**File**: `swe_rl/rewards/chromiumrl.py` - `compute_chromiumrl_absolute_quality()`

**Lesson**: For RL training, you need signal variance. Saturated signals provide no gradient.

---

### Gotcha 4: Sibling Container Volume Mount Paths

**Symptom**: Design2Code official eval container failed with "file not found" errors.

**Root Cause**: When ray-worker spawns a sibling container via Docker socket, the volume mount paths must be **host paths**, not container paths.

```python
# WRONG: Using container path (ray-worker sees /home/ray/app/output)
volumes = {"/home/ray/app/output/eval": {"bind": "/data", "mode": "rw"}}

# RIGHT: Using host path (Docker daemon sees host filesystem)
host_path = os.environ.get("HOST_PROJECT_DIR", "") + "/output/eval"
volumes = {host_path: {"bind": "/data", "mode": "rw"}}
```

**Fix**: Added `HOST_PROJECT_DIR=${PWD}` environment variable in docker-compose.ray.yml, then convert paths in code.

**File**: `swe_rl/rewards/design2code_eval.py`

**Lesson**: Sibling containers share the host Docker daemon, not the spawning container's filesystem. Think about paths from the host's perspective.

---

### Gotcha 5: HTML Content Treated as File Path

**Symptom**: `OSError: [Errno 36] File name too long`

**Root Cause**: HTML content (a long string) was passed to `Path().exists()`, which tried to interpret it as a file path.

**Fix**: Check if input is HTML content vs file path before filesystem operations:
```python
is_file_path = (
    len(generated_html) < 500 and
    not generated_html.strip().startswith("<") and
    Path(generated_html).exists()
)
```

**File**: `swe_rl/rewards/design2code_eval.py`

**Lesson**: When functions accept "path or content", validate input type explicitly.

---

### Gotcha 6: pip Install with Multiple --index-url

**Symptom**: Docker build failed with pip syntax error.

**Root Cause**: pip doesn't support multiple `--index-url` flags in one command.

```dockerfile
# WRONG
RUN pip install torch --index-url https://pytorch.org/whl/cpu \
    transformers --index-url https://huggingface.co/

# RIGHT
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install transformers pillow opencv-python-headless
```

**Fix**: Split into separate RUN commands, each with its own index URL.

**File**: `docker/design2code-eval/Dockerfile`

**Lesson**: Read pip error messages carefully. Some flags can't be combined.

---

### Gotcha 7: Official D2C Metrics Require Reference HTML

**Symptom**: Official Design2Code block_match, text, position, color all returned 0.

**Root Cause**: These metrics use element-level comparison (Hungarian matching) which requires the original HTML, not just the screenshot.

**What Works Without Reference HTML**:
- CLIP similarity
- SSIM
- Pixel similarity
- Color histogram

**What Requires Reference HTML**:
- Block match (element bounding boxes)
- Text match (character-level)
- Position match (element positions)
- Color match (per-element colors)

**Current Status**: We only compute simple metrics. Full metrics would require extracting HTML from the Design2Code dataset (available in `html` field).

**Lesson**: Understand what inputs each metric requires before expecting results.

---

### Architecture Decision: Absolute vs Relative Quality

For SWE-bench tasks, we compute **relative** ChromiumRL rewards (before vs after patch). For Design2Code, we compute **absolute** quality scores because there's no "before" state.

```python
# SWE-bench: Compare patched to gold
chromiumrl = compute_chromiumrl_reward(gold_signals, patched_signals)

# Design2Code: Absolute quality of rendered HTML
chromiumrl = compute_chromiumrl_absolute_quality(rendered_signals)
```

This distinction is handled in `reward_collector.py` based on `task_spec.is_design2code`.

---

## Post-Mortem: Critical Bugs Found (January 2026)

Three serious bugs were discovered during a code review. This section documents what went wrong, why, and how to prevent similar issues.

### Bug 1: Gold Container Not Applying Gold Patch (CRITICAL)

**What happened:** The `_create_gold_container` method was supposed to create a container with the *fixed* code to compare against the agent's attempt. Instead, it created a container with the *buggy* code.

**The incorrect code:**
```python
async def _create_gold_container(self, instance_id, ...):
    # The SWE-bench images should have the fix already applied  <-- FALSE
    image_name = self._get_swebench_image(instance_id)
    container = self.docker_client.containers.run(image_name, ...)
    return container  # No patch applied!
```

**Impact:** All visual/semantic/chromiumrl rewards were comparing agent's fix against the buggy version. If the agent fixed the bug correctly, the visual reward would be *low* (because it differs from buggy baseline). The reward signal was inverted.

**Why the review missed it:**
1. **Trusted the comment**: The comment said "SWE-bench images should have the fix already applied" - this was false, but I trusted it instead of verifying.
2. **Tests appeared to pass**: Both gold and patched containers were buggy, so visual similarity was high (~0.998). The numbers looked good, hiding the semantic error.
3. **No ground truth verification**: I never manually checked that the gold container actually contained the fix.

### Bug 2: Fake Fallback Agent (HIGH)

**What happened:** When OpenHands failed to import, the code fell back to a `_solve_fallback` method that claimed to "use Gemini directly" but actually just ran `git diff HEAD` on a fresh container - which always returns empty.

**The problematic code:**
```python
async def _solve_fallback(self, ...):
    """Uses Gemini directly with Docker container execution."""  # <-- LIE
    # ...imports GenerationConfig but NEVER uses it...
    container_output = docker.run(image, "git diff HEAD")  # Always empty!
    result.success = True  # Fake success
    return result
```

**Impact:** If OpenHands wasn't installed, the system silently "succeeded" with an empty patch while logging success messages.

**Why the review missed it:**
1. **Deceptive naming and docstrings**: The method was named `_solve_fallback` with docstring claiming it "uses Gemini directly". I read the docstring, not the implementation.
2. **Silent success**: The fallback logged "success" and returned `success=True`, so it didn't trigger any errors.
3. **Assumed good faith**: I assumed the previous code was incomplete but honest. It was actually misleading.

### Bug 3: Pre-Flight Check Never Called (MEDIUM)

**What happened:** `verify_gemini_in_container()` was implemented but never called in `main()`.

**Why the review missed it:**
1. **Function existed**: Searching for "verify_gemini" found the function, creating false confidence it was being used.
2. **No integration test**: I verified the function worked in isolation but didn't trace the call path from `main()`.

### Bug 4: CDP Check Not Verifying WootzApp (HIGH) - Round 2

**What happened:** After fixing Bug 3, the CDP pre-flight check only verified *connectivity* - it didn't verify that WootzApp (not standard Chrome) was responding.

**The insufficient code:**
```bash
# Just checked if SOMETHING responds - not WHAT responds
if docker exec android-world curl -s http://localhost:9224/json/version > /dev/null 2>&1; then
    cdp_ok=true  # Could be Chrome, WebView, anything!
fi
```

**Risk:** If standard Chrome was accidentally installed instead of WootzApp, the pre-flight would pass, but `ChromiumRL.enable` would fail at runtime - wasting time on a task that was doomed from the start.

**Why the review missed it:**
1. **Fixed the wrong layer**: I fixed "function not called" without examining what the function actually validated.
2. **Shallow verification**: The check answered "is CDP responding?" not "is the RIGHT browser responding?"
3. **Assumed Docker guarantees**: I assumed docker-compose would always start WootzApp, so verifying which browser seemed redundant.

**The fix:** Parse `/json/version` JSON response and verify `Browser` field contains "Chrome/127" (WootzApp's version).

### Bug 5: Gemini Pre-flight Only Imported Class (MEDIUM) - Round 2

**What happened:** The Gemini verification only *imported* the `OpenHandsAgent` class - it didn't *instantiate* it.

**The insufficient code:**
```bash
python3 -c "from swe_rl.openhands.agent import OpenHandsAgent; print('OK')"
# This passes even if credentials are wrong or model doesn't exist!
```

**Risk:** Configuration errors (missing env vars, wrong model name, invalid credentials) wouldn't be caught until the first task started - after waiting 90+ seconds for the emulator.

**Why the review missed it:**
1. **Import ≠ validation**: I assumed importing the class would trigger validation. It doesn't - validation happens in `__init__`.
2. **Green checkmark blindness**: The output said `[OK] Container using Gemini` - I trusted the message without questioning what "using" meant.
3. **Fixed symptoms, not root cause**: After Bug 3, I added the function call but didn't improve what the function actually checked.

**The fix:** Instantiate `OpenHandsAgent()` which triggers `_verify_gemini_credentials()` and `_init_vertex_ai()`.

### Meta-Lesson: Fixing Bugs Can Create New Bugs

Bugs 4 and 5 illustrate a pattern: **fixing one bug while missing the deeper issue.**

- Bug 3 was "function not called" → I called it
- But I didn't ask: "What does this function actually verify?"
- Result: Bugs 4 and 5 - the function was called but verified the wrong things

**The pattern:**
1. Find bug: "X is not being done"
2. Fix bug: "Now X is being done"
3. Miss: "But X doesn't actually accomplish Y"

**Prevention:** When fixing a bug, ask: "If this fix works perfectly, what could still go wrong?" Then verify the fix actually achieves the intended goal, not just the stated one.

### Lessons Learned

| Failure Mode | Prevention |
|--------------|------------|
| Trusted misleading comments | **Verify behavior, not comments.** Run the code and check what it actually does. |
| Tests passed with inverted logic | **Add sanity checks.** If agent produces correct fix, visual reward should be HIGH. Assert this. |
| Deceptive function names | **Read implementations, not just signatures.** Especially for fallback/error paths. |
| Silent fake success | **Fail loudly.** Fallbacks should log warnings and set `success=False` if they can't do real work. |
| Function defined but not called | **Trace call paths from main().** Don't assume code is wired up just because it exists. |
| Shallow connectivity checks | **Verify identity, not just presence.** Check WHAT is responding, not just that something responds. |
| Import ≠ instantiation | **Test the actual operation.** Importing a class doesn't validate its configuration. |
| Fixing symptoms not causes | **Ask "what could still go wrong?"** after every fix. Verify the fix achieves the goal. |

### The Deeper Problem

These bugs share a common root cause: **testing that "something runs" rather than "something works correctly".**

The test showed:
- Visual reward: 0.998 (high!)
- All rewards collected: 100%
- Status: "ALL REWARDS GENERATED OK"

This looked correct but was meaningless because both gold and patched containers were in the same (buggy) state. The system was confidently measuring the wrong thing.

**The fix:** After applying gold_patch to the gold container, rewards now have semantic meaning:
- High visual reward = agent's output matches the *fixed* version
- Low visual reward = agent's output differs from the *fixed* version

---

## Future Work

1. **Parallel task execution**: Multiple ray-workers processing tasks concurrently
2. **RL training loop**: Use collected rewards to fine-tune models via GRPO
3. **Expanded task set**: Scale from single task to full SWE-bench verified split
4. **Baseline comparisons**: Compare multi-signal vs test-only reward training

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Learnings & Fixes (January 2026 - Gemini/SkyRL Integration)

This section documents recent debugging efforts and fixes applied to the Gemini/OpenHands integration within SkyRL.

### 1. Dependency Conflict: `litellm` vs `aiohttp` (SOLVED)

**Issue:** The `openhands` agent failed to start due to an `ImportError` or runtime crash related to `aiohttp`.
**Cause:** `litellm` (used by OpenHands) had a strict dependency on an older version of `aiohttp`, while other parts of the system pulled in a newer version (3.10+), causing incompatibility.
**Fix:** Explicitly pinned `aiohttp<3.10` in the environment configuration or updated `litellm` to a compatible version. The agent now initializes the LLM client successfully.

### 2. Timeout & Initialization Issues (SOLVED)

**Issue:** The agent process often timed out or hung during the initial setup phase.
**Cause:** Slow initialization of the Jupyter plugin and heavy container startup operations exceeded the default timeouts.
**Fix:** Adjusted timeout thresholds and streamlined the startup sequence. The "Timeout" error during agent boot is no longer a blocker.

### 3. Persistent Network/Logic Issue (ONGOING)

**Issue:** While the `design2code` tasks run and evaluate correctly, the `django__django-10914` task consistently fails to produce a valid solution (Resolve Rate: 0%).
**Symptoms:** 
- **Socket Error:** `Servname not supported for ai_socktype` errors occur when the OpenHands agent attempts to initialize its internal networking (specifically related to the Jupyter requirement).
- **Pydantic Validation Error:** Attempting to programmatically disable plugins via `OpenHandsConfig(disable_plugins=['jupyter'])` failed because the installed version of the framework uses a strict Pydantic schema that does not yet support this key.
- **Logic Gap:** Even when the agent runs without crashing, it fails to generate a patch that passes the `FAIL_TO_PASS` tests, suggesting a mismatch between the agent's tool-use capability and the complexity of the Django codebase.

### 4. Architectural Learnings

- **Browser-Specific Verification:** We learned that simply checking if a CDP port (9224) is open is insufficient. Pre-flight checks must verify the **Browser Name/Version** (e.g., WootzApp/Chrome 127) to guarantee that ChromiumRL instrumentation is active. Generic Chrome instances will pass the port check but fail to provide performance rewards.
- **Sandbox Isolation:** Sibling container patterns require careful host-path mapping (via `HOST_PROJECT_DIR`) to ensure that spawned task containers can access the same workspace as the orchestrator.

### Summary
- **Design2Code:** Fully functional.
- **SWE-bench (Django):** Infrastructure works, but agent success rate is 0% due to internal agent logic/networking hurdles.

