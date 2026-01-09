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

## Future Work

1. **Parallel task execution**: Multiple ray-workers processing tasks concurrently
2. **RL training loop**: Use collected rewards to fine-tune models via GRPO
3. **Expanded task set**: Scale from single task to full SWE-bench verified split
4. **Baseline comparisons**: Compare multi-signal vs test-only reward training

---

## License

MIT License. See [LICENSE](LICENSE) for details.
