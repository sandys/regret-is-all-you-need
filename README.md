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

### Execution

```bash
# Run all tasks
./scripts/run_all_tasks.sh

# Run single task
./scripts/run_all_tasks.sh --task django__django-10880

# Force full rebuild (after Dockerfile changes)
./scripts/run_all_tasks.sh --force-rebuild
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
