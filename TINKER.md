# Tinker RL Environment Format

**Date:** 2026-01-24

**Current runtime note:** this is an architecture reference. For production
commands, use `README.md`. Current compose service names are
`griddly-ray-head`, `griddly-ray-worker`, `griddly-ray-worker-tinker`,
`griddly-android-world`, and `griddly-clip-server`.

This document specifies the third environment format (Tinker) that wraps EnvActor for token-based RL training with Tinker Cookbook.

---

## Overview

Add `w8_rl/tinker/` module that wraps EnvActor directly (like SkyRL and OpenEnv do) to be compatible with Tinker Cookbook's token-based RL training. This creates a third env format alongside "skyrl" and "openenv".

**Key Architecture Insight:**
- **Environment runs in Docker containers** - `griddly-ray-worker` runs the training script, `griddly-android-world` runs the emulator
- **Tinker handles training/sampling** (their GPUs) - `sample()`, `forward_backward()`, `optim_step()`
- **Your script orchestrates from inside `griddly-ray-worker`** - sends tokens/losses to Tinker API

**CRITICAL: Docker-Only Execution**
- All Tinker scripts run inside `griddly-ray-worker` container (via `docker compose run`)
- NEVER run `python scripts/run_design2code_tinker.py` directly on host
- The shell script handles container orchestration automatically

**Key Challenge:** Bridge EnvActor (ObsRef/string-based) ↔ Tinker (token-based)

---

## Module Structure

```
w8_rl/tinker/
├── __init__.py              # Exports main classes
├── env_adapter.py           # TinkerEnvAdapter wrapping EnvActor directly
├── types.py                 # Type definitions (Action, Observation, StepResult)
├── renderer.py              # ObsRef ↔ Token conversion
├── dataset.py               # W8RLEnvGroupBuilder, W8RLRLDataset
├── ray_utils.py             # await_ray() helper for Ray calls
├── compat.py                # Tinker API compatibility wrapper (if needed)
└── config.py                # TinkerConfig dataclass

scripts/
├── run_design2code_tinker.sh   # Shell script (matches existing patterns)
└── run_design2code_tinker.py   # Python runner
```

---

## Key Classes

### 1. TinkerEnvAdapter (`env_adapter.py`)

Wraps **EnvActor directly** (like SkyRL/OpenEnv) to implement Tinker's async Env interface:

```python
class TinkerEnvAdapter:
    """
    Tinker Env adapter that wraps EnvActor directly.

    Parallel to:
    - SkyRL's RayBackedTextEnv (wraps EnvActor → BaseTextEnv)
    - OpenEnv's OpenEnvDeployment (wraps EnvActor → HTTP API)
    """

    def __init__(
        self,
        task_id: str,
        task_payload: dict,
        renderer: W8RLRenderer,
        env_actor: Optional["ray.actor.ActorHandle"] = None,
        max_tokens: int = 2048,
    ):
        self._task_id = task_id
        self._task_payload = task_payload
        self._renderer = renderer
        self._env_actor = env_actor  # Injected or created
        self._max_tokens = max_tokens
        self._epoch = 0
        self._step_id = 0
        self._initialized = False

    async def initial_observation(self) -> Tuple[Observation, StopCondition]:
        """Initialize episode via EnvActor.reset_external()."""
        from w8_rl.tinker.ray_utils import await_ray

        # Call EnvActor via await_ray helper (avoids event-loop issues)
        obs_ref, epoch, step_id = await await_ray(
            self._env_actor.reset_external.remote(self._task_payload)
        )
        self._epoch = epoch
        self._step_id = step_id
        self._initialized = True

        # Convert ObsRef → tokenized Observation
        obs = self._renderer.obsref_to_observation(obs_ref, self._task_payload)
        stop = StopCondition(
            max_tokens=self._max_tokens,
            stop_sequences=["</action>"],
            include_stop_sequence=True,
        )
        return obs, stop

    async def step(self, action: Action) -> StepResult:
        """Execute token sequence via EnvActor.step_external()."""
        from w8_rl.tinker.ray_utils import await_ray

        # Decode tokens → action string (MUST emit valid action format)
        action_text = self._renderer.tokens_to_action(action)

        # Call EnvActor via await_ray helper
        obs_ref, reward, done, info = await await_ray(
            self._env_actor.step_external.remote(
                action=action_text,
                epoch=self._epoch,
                step_id=self._step_id,
            )
        )
        self._step_id += 1

        # Convert ObsRef → tokenized Observation
        next_obs = self._renderer.obsref_to_observation(obs_ref, self._task_payload)

        return StepResult(
            reward=reward,
            episode_done=done,
            next_observation=next_obs,
            next_stop_condition=StopCondition(max_tokens=self._max_tokens),
            metrics=self._extract_metrics(info),
            logs={"action_preview": action_text[:100]},
        )

    async def close(self):
        """Cleanup via EnvActor.close_external()."""
        from w8_rl.tinker.ray_utils import await_ray

        if self._env_actor:
            await await_ray(self._env_actor.close_external.remote())
```

**Flow (mirrors SkyRL/OpenEnv pattern):**
1. `initial_observation()` → `EnvActor.reset_external()` → ObsRef → tokenized `Observation`
2. `step(tokens)` → decode → `EnvActor.step_external()` → ObsRef → `StepResult`

### 2. W8RLRenderer (`renderer.py`)

Handles ObsRef ↔ token conversion (parallel to SkyRL's `obsref_adapter.py`):

```python
class W8RLRenderer:
    """
    Converts between ObsRef (internal) and Tinker tokens.

    Parallel to:
    - SkyRL's obsref_adapter: ObsRef → ConversationType
    - OpenEnv's obsref_adapter: ObsRef → W8RLObservation
    """

    def __init__(
        self,
        tokenizer: "tinker.Tokenizer",
        action_end_token: str = "</action>",
    ):
        self._tokenizer = tokenizer
        self._action_end = action_end_token

    def obsref_to_observation(
        self,
        obs_ref: ObsRef,
        task_payload: dict,
    ) -> Observation:
        """
        Convert ObsRef → tokenized Observation (tinker.ModelInput).

        Builds prompt from:
        - System prompt (task description)
        - Current state (URL, signals)
        - Reference image (for Design2Code)
        """
        messages = self._build_messages(obs_ref, task_payload)
        tokens = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        return tinker.ModelInput(tokens=tokens)

    def tokens_to_action(self, tokens: Action) -> str:
        """Decode token sequence and wrap in action format.

        CRITICAL: Must emit <action>{"type":"submit",...}</action> format.
        See 'Action Format Contract' section for details.
        """
        import json
        raw_text = self._tokenizer.decode(tokens)

        # If already wrapped, return as-is
        if raw_text.strip().startswith("<action>"):
            return raw_text

        # Wrap as submit action (Design2Code)
        payload = {"type": "submit", "content": raw_text}
        return f"<action>{json.dumps(payload)}</action>"

    def _build_messages(self, obs_ref: ObsRef, task_payload: dict) -> list[dict]:
        """Build chat messages from ObsRef (like obsref_to_conversation)."""
        return [
            {"role": "system", "content": self._system_prompt(task_payload)},
            {"role": "user", "content": self._observation_content(obs_ref)},
        ]
```

### 3. W8RLEnvGroupBuilder (`dataset.py`)

Creates N env copies for GRPO training (matches Tinker's `EnvGroupBuilder` interface):

```python
class W8RLEnvGroupBuilder:
    """
    Creates group of TinkerEnvAdapter instances for same task.

    Each adapter wraps its own EnvActor. Envs are SINGLE-USE:
    - Fresh EnvActor created per env (no pooling)
    - Discarded after one episode
    - This differs from SkyRL which reuses EnvActors via reset_external()
    """

    def __init__(
        self,
        task_id: str,
        task_payload: dict,
        renderer: W8RLRenderer,
        group_size: int = 4,
    ):
        self.task_id = task_id
        self.task_payload = task_payload
        self.renderer = renderer
        self.group_size = group_size

    def make_envs(self) -> list[TinkerEnvAdapter]:
        """Create group_size independent environments for same task.

        Each env gets a FRESH EnvActor (no pooling/reuse).
        """
        envs = []
        for i in range(self.group_size):
            env_actor = self._create_env_actor()
            envs.append(TinkerEnvAdapter(
                task_id=self.task_id,
                task_payload=self.task_payload,
                renderer=self.renderer,
                env_actor=env_actor,
            ))
        return envs

    def _create_env_actor(self) -> "ray.actor.ActorHandle":
        """Create new EnvActor (like SessionManager does for OpenEnv).

        IMPORTANT: Must use EnvActor (Ray actor wrapper), NOT EnvActorBase.
        EnvActorBase is not a Ray actor and will crash if .remote() is called.
        """
        import uuid
        from w8_rl.rollout.env_actor import EnvActor  # Ray actor, NOT EnvActorBase
        # Include UUID to avoid naming collisions in GRPO groups
        actor_name = f"tinker-env-{self.task_id}-{uuid.uuid4().hex[:8]}"
        return EnvActor.options(name=actor_name).remote()

    def compute_group_rewards(self, trajectories: list[Trajectory]) -> list[float]:
        """Compute final rewards (e.g., relative ranking for GRPO)."""
        return [sum(t.reward for t in traj.transitions) for traj in trajectories]

    def logging_tags(self) -> list[str]:
        return [self.task_id]
```

### 4. W8RLRLDataset (`dataset.py`)

Yields EnvGroupBuilders for training batches:

```python
class W8RLRLDataset:
    """Dataset of Design2Code tasks for Tinker RL training."""

    def __init__(
        self,
        tasks: list[dict],
        renderer: W8RLRenderer,
        group_size: int = 4,
        batch_size: int = 8,
        shuffle: bool = True,
    ):
        self.tasks = tasks
        self.renderer = renderer
        self.group_size = group_size
        self.batch_size = batch_size
        if shuffle:
            import random
            random.shuffle(self.tasks)

    def get_batch(self, i_batch: int) -> list[W8RLEnvGroupBuilder]:
        """Get batch of EnvGroupBuilders for iteration i_batch."""
        start = (i_batch * self.batch_size) % len(self.tasks)
        batch_tasks = self.tasks[start : start + self.batch_size]

        return [
            W8RLEnvGroupBuilder(
                task_id=t["instance_id"],
                task_payload=t,
                renderer=self.renderer,
                group_size=self.group_size,
            )
            for t in batch_tasks
        ]

    def __len__(self) -> int:
        return (len(self.tasks) + self.batch_size - 1) // self.batch_size
```

---

## Type Definitions (`types.py`)

Based on Tinker Cookbook's `rl/types.py`:

```python
Action: TypeAlias = list[int]           # Token IDs from sampler
Observation: TypeAlias = tinker.ModelInput  # Tokenized prompt
Logprobs: TypeAlias = list[float]       # Log probabilities
Metrics: TypeAlias = dict[str, float | int]
Logs: TypeAlias = dict[str, str | int | float]

@dataclass
class StopCondition:
    max_tokens: int = 512
    stop_sequences: List[str] = field(default_factory=list)
    include_stop_sequence: bool = True

@dataclass
class TokensWithLogprobs:
    tokens: Action
    logprobs: Logprobs

@dataclass
class StepResult:
    reward: float
    episode_done: bool
    next_observation: Observation
    next_stop_condition: StopCondition
    metrics: Metrics = field(default_factory=dict)
    logs: Logs = field(default_factory=dict)

@dataclass
class Transition:
    ob: Observation                   # Pre-action state
    ac: TokensWithLogprobs           # Action with log probs
    reward: float
    episode_done: bool
    metrics: Metrics = field(default_factory=dict)
    logs: Logs = field(default_factory=dict)

@dataclass
class Trajectory:
    transitions: list[Transition]
    final_ob: Observation             # Terminal state
```

---

## Action Format Contract

**CRITICAL:** EnvActor only understands specific action formats. The renderer MUST emit actions in one of these formats:

### JSON Format (Preferred for Design2Code)
```
<action>{"type":"submit","content":"<html>...</html>"}</action>
```

### Tag Format (Alternative)
```
<action type="submit" content="<html>...</html>"/>
```

**The renderer's `tokens_to_action()` output MUST:**
1. Be wrapped in `<action>...</action>` tags
2. Include `"type":"submit"` for Design2Code tasks
3. Include `"content":"..."` with the generated HTML

**If tokens decode to invalid format:**
- EnvActor treats it as NOOP
- Submit never happens
- Episode fails with no reward

### Renderer Implementation

```python
def tokens_to_action(self, tokens: Action) -> str:
    """Decode tokens and wrap in action format."""
    raw_text = self._tokenizer.decode(tokens)

    # If already wrapped, return as-is
    if raw_text.strip().startswith("<action>"):
        return raw_text

    # Otherwise, wrap as submit action (Design2Code)
    import json
    payload = {"type": "submit", "content": raw_text}
    return f"<action>{json.dumps(payload)}</action>"
```

---

## Task Payload Schema

**CRITICAL:** The task payload passed to `reset_external()` must include all fields required by EnvActor for the task type.

### Design2Code Payload

```python
task_payload = {
    # Required fields
    "task_type": "design2code",           # MUST be "design2code"
    "instance_id": "design2code_0000",    # Task identifier
    "problem_statement": "...",           # Task description

    # Required for evaluation
    "reference_image": "/path/to/ref.png",  # Ground truth image
    "reference_html": "/path/to/ref.html",  # Ground truth HTML (for semantic reward)

    # Optional
    "task_dir": "/path/to/task/dir",      # Task directory
}
```

### Loading via TaskExecutor

```python
from w8_rl.tasks.executor import TaskExecutor

executor = TaskExecutor()
spec = executor.load_task("design2code_0000")

task_payload = {
    "task_type": "design2code",
    "instance_id": spec.instance_id,
    "problem_statement": spec.problem_statement,
    "reference_image": str(spec.reference_image),
    "reference_html": str(spec.task_dir / "reference.html"),
    "task_dir": str(spec.task_dir),
}
```

---

## Ray Await Helper

**CRITICAL:** Do not use `await actor.method.remote()` directly. Use the `await_ray()` helper to avoid event-loop issues and enforce timeouts.

```python
# w8_rl/tinker/ray_utils.py
import asyncio
import ray

# Default timeout for Ray calls (matches W8-RL's general timeout policy)
DEFAULT_RAY_TIMEOUT_S = 300.0  # 5 minutes

async def await_ray(obj_ref, timeout_s: float = DEFAULT_RAY_TIMEOUT_S):
    """Await a Ray ObjectRef in an async context with timeout.

    Args:
        obj_ref: Ray ObjectRef to await
        timeout_s: Timeout in seconds (default: 300s)

    Returns:
        Result from the Ray call

    Raises:
        asyncio.TimeoutError: If the call exceeds timeout_s
    """
    loop = asyncio.get_event_loop()

    async def _get():
        return await loop.run_in_executor(None, ray.get, obj_ref)

    return await asyncio.wait_for(_get(), timeout=timeout_s)
```

**Timeout Policy:**
- Default: 300 seconds (5 minutes) for most operations
- Override per-call: `await await_ray(ref, timeout_s=60.0)`
- On timeout: `asyncio.TimeoutError` is raised, episode should fail gracefully

### Usage in TinkerEnvAdapter

```python
async def initial_observation(self):
    # WRONG: await self._env_actor.reset_external.remote(...)

    # CORRECT: Use await_ray helper
    from w8_rl.tinker.ray_utils import await_ray
    obs_ref, epoch, step_id = await await_ray(
        self._env_actor.reset_external.remote(self._task_payload)
    )
```

---

## Run Script (`scripts/run_design2code_tinker.sh`)

```bash
#!/usr/bin/env bash
set -euo pipefail

# REQUIRED: Tinker API key must be set
if [ -z "${TINKER_API_KEY:-}" ]; then
    echo "ERROR: TINKER_API_KEY environment variable is required" >&2
    echo "Get your API key from Tinker console and export it:" >&2
    echo "  export TINKER_API_KEY='your-api-key'" >&2
    exit 1
fi

INSTANCE_ID="${1:-design2code_0000}"
shift || true

# Detect Docker socket GID
if [ -S /var/run/docker.sock ]; then
    export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
else
    export DOCKER_GID=998
fi

docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-ray-head griddly-android-world

# Wait for CDP...

docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  -e RAY_ADDRESS="${RAY_ADDRESS:-ray://griddly-ray-head:10001}" \
  -e TINKER_API_KEY="${TINKER_API_KEY}" \
  griddly-ray-worker \
  python scripts/run_design2code_tinker.py --instance-id "${INSTANCE_ID}" "$@"
```

---

## Architecture

**Key Insight:** Wrap EnvActor DIRECTLY (like SkyRL and OpenEnv do), not through SkyRL layer.

**CRITICAL:** Everything runs in Docker containers. The diagram below shows container boundaries.

```
┌─────────────────────────────────────────────────────────────────┐
│  HOST MACHINE                                                    │
│  Only runs: ./scripts/run_design2code_tinker.sh                 │
│  (which launches Docker containers)                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ docker compose run
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  griddly-ray-worker CONTAINER                                            │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ Training Script (scripts/run_design2code_tinker.py)      │    │
│  │  - Orchestrates rollouts                                 │    │
│  │  - Calls Tinker sample() for token generation           │    │
│  │  - Sends forward_backward() / optim_step() to Tinker    │    │
│  └────────────────────┬────────────────────────────────────┘    │
│                       │                                          │
│  ┌────────────────────▼────────────────────────────────────┐    │
│  │ TinkerEnvAdapter (w8_rl/tinker/env_adapter.py)          │    │
│  │  - Implements Tinker Env interface                       │    │
│  │  - initial_observation() → tokenized prompt              │    │
│  │  - step(tokens) → reward, done, next_obs                │    │
│  │  - WRAPS EnvActor DIRECTLY (like SkyRL/OpenEnv)         │    │
│  │  - Uses await_ray() helper for Ray calls                │    │
│  └────────────────────┬────────────────────────────────────┘    │
│                       │                                          │
│  ┌────────────────────▼────────────────────────────────────┐    │
│  │ W8RLRenderer (w8_rl/tinker/renderer.py)                 │    │
│  │  - obsref_to_observation() → tinker.ModelInput           │    │
│  │  - tokens_to_action() → <action>JSON</action>           │    │
│  └────────────────────┬────────────────────────────────────┘    │
│                       │                                          │
│  ┌────────────────────▼────────────────────────────────────┐    │
│  │ EnvActor (Ray Actor) - NOT EnvActorBase!                │    │
│  │  - reset_external(task_payload) → (ObsRef, epoch, step) │    │
│  │  - step_external(action, epoch, step) → (ObsRef, r, d)  │    │
│  │  - close_external()                                      │    │
│  └────────────────────┬────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
                              │ Ray / Docker API
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  task-{instance_id} CONTAINER (spawned by EnvActor)             │
│  Per-task web server (e.g., Design2Code HTML server)            │
│  Launched dynamically on Docker network                          │
└─────────────────────────────────────────────────────────────────┘
                              │ CDP (Chrome DevTools Protocol)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  griddly-android-world CONTAINER                                         │
│  Android Emulator + WootzApp Browser                             │
│  Renders task URL, provides ChromiumRL signals                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ API calls (tokens/losses)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Tinker Infrastructure (Remote GPUs)                             │
│  - sample(): Policy inference, returns tokens + logprobs         │
│  - forward_backward(): Gradient computation                      │
│  - optim_step(): Weight updates                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Comparison with existing formats:**

| Format | Wraps | Interface |
|--------|-------|-----------|
| **SkyRL** | EnvActor → RayBackedTextEnv | `init(prompt)` / `step(action_str)` |
| **OpenEnv** | EnvActor → OpenEnvDeployment | HTTP POST `/reset`, `/step`, `/close` |
| **Tinker** | EnvActor → TinkerEnvAdapter | `initial_observation()` / `step(tokens)` |

---

## Files to Create

| File | Purpose |
|------|---------|
| `w8_rl/tinker/__init__.py` | Module exports |
| `w8_rl/tinker/types.py` | Type definitions |
| `w8_rl/tinker/renderer.py` | ObsRef ↔ token conversion + action format |
| `w8_rl/tinker/env_adapter.py` | TinkerEnvAdapter class |
| `w8_rl/tinker/dataset.py` | EnvGroupBuilder, RLDataset |
| `w8_rl/tinker/config.py` | Configuration dataclass |
| `w8_rl/tinker/ray_utils.py` | `await_ray()` helper for Ray calls |
| `w8_rl/tinker/compat.py` | Tinker API compatibility wrapper (if needed) |
| `scripts/run_design2code_tinker.sh` | Shell runner (Docker orchestration) |
| `scripts/run_design2code_tinker.py` | Python runner (runs inside container) |

## Files to Modify

| File | Change |
|------|--------|
| `pyproject.toml` | Add `tinker` optional dependency |
| `Dockerfile.ray-worker` | Install tinker dependency |
| `README.md` | Document Tinker format |

---

## Dependencies

Add to `pyproject.toml`:
```toml
[project.optional-dependencies]
tinker = [
    "tinker>=0.1.0",
    "chz>=0.1.0",
]
```

### Docker Build: Installing Tinker in griddly-ray-worker

The `tinker` dependency must be installed in the `griddly-ray-worker` container. Add to `Dockerfile.ray-worker`:

```dockerfile
# Install tinker optional dependency
RUN pip install tinker chz
```

Or use uv with extras:

```dockerfile
# In pyproject.toml, tinker is an optional dependency
RUN uv pip install -e ".[tinker]"
```

**Verification:**
```bash
# Rebuild container with tinker
docker compose -f docker-compose.ray.yml --profile standalone build griddly-ray-worker

# Verify tinker is installed
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  griddly-ray-worker python -c "import tinker; print('tinker OK')"
```

### Tinker API Compatibility

The adapter uses these Tinker APIs (verify they exist in your Tinker version):
- `tinker.ServiceClient()` - main client
- `tinker.load_tokenizer(model_name)` - tokenizer loader
- `tokenizer.apply_chat_template(messages, tokenize=True)` - prompt formatting
- `tokenizer.decode(tokens)` - token decoding
- `tinker.ModelInput(tokens=...)` - observation wrapper

If any API is missing, create a compatibility wrapper in `w8_rl/tinker/compat.py`.

---

## Tests to Create

```
tests/tinker/
├── __init__.py
├── test_env_adapter.py      # Adapter unit tests
├── test_renderer.py         # Token conversion tests
├── test_dataset.py          # EnvGroupBuilder tests
└── test_integration.py      # End-to-end flow
```

---

## Verification

```bash
# 0. Set Tinker API key (REQUIRED for all Tinker operations)
export TINKER_API_KEY='your-api-key-from-tinker-console'

# 1. Rebuild container with tinker
docker compose -f docker-compose.ray.yml --profile standalone build griddly-ray-worker

# 2. Run with stub policy (verifies adapter works)
./scripts/run_design2code_tinker.sh design2code_0000 --policy stub

# 3. Run with Qwen model
./scripts/run_design2code_tinker.sh design2code_0000 --model Qwen/Qwen2.5-7B-Instruct

# 4. Run unit tests
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  griddly-ray-worker pytest tests/tinker/ -v

# 5. Verify output files
cat output/tinker_results.jsonl | jq '.reward'
```

---

## Key Design Decisions

1. **Async Adapter with Ray Helper**: Tinker is async, EnvActor uses Ray. Use `await_ray()` helper (NOT direct `await actor.method.remote()`).

2. **Single-Use Envs (No Pooling)**: Per Tinker spec, TinkerEnvAdapter instances are discarded after one episode. EnvActors are created fresh for each env in `make_envs()`. This differs from SkyRL which reuses EnvActors via `reset_external()`.

3. **Shared Renderer**: One tokenizer per EnvGroupBuilder for efficiency.

4. **Reward Passthrough**: EnvActor gives reward only on `done=True`. Final rewards computed by EnvGroupBuilder.

5. **Stop on `</action>`**: Action generation stops when end tag is encountered.

6. **Direct EnvActor Wrapping**: Like SkyRL/OpenEnv, no intermediate layers. Use `EnvActor` (Ray actor), NOT `EnvActorBase`.

7. **Docker-Only Execution**: All scripts run inside `griddly-ray-worker` container. Never on host.

8. **Unique Actor Names**: Include UUID in actor names to avoid collisions in GRPO groups.

9. **Timeout Policy**: All Ray calls use `await_ray()` with configurable timeout (default 5 minutes).

---

# Implementation Plan

## Phase 0: Tinker Baseline Verification (Inside Container)

**Goal:** Verify Tinker auth + containerized loop + remote GPUs work before writing any adapter code.

**CRITICAL:** All verification runs inside Docker containers, not on host.

### Step 0.1: Set API Key and Build Container

```bash
# Set API key on HOST (will be passed to container)
export TINKER_API_KEY="your-api-key-from-tinker-console"

# Build the griddly-ray-worker container with tinker dependency
docker compose -f docker-compose.ray.yml --profile standalone build griddly-ray-worker
```

### Step 0.2: Run Tinker Examples Inside Container

```bash
# Start an interactive shell in griddly-ray-worker
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  -e TINKER_API_KEY="${TINKER_API_KEY}" \
  griddly-ray-worker bash

# Inside container: clone and test cookbook
git clone https://github.com/thinking-machines-lab/tinker-cookbook.git /tmp/tinker-cookbook
cd /tmp/tinker-cookbook
pip install -e .

# Run examples
python -m tinker_cookbook.recipes.rl_basic
python -m tinker_cookbook.recipes.rl_loop
python -m tinker_cookbook.recipes.code_rl.train
```

**If these run successfully inside container:**
- Auth is correct
- Containerized loop works
- Remote GPUs are accessible
- Ready to write adapter

**If they fail:**
- Fix Tinker setup before proceeding
- Don't write adapter code until baseline works
- Check `TINKER_API_KEY` is correctly passed to container

---

## Phase 1: Types and Renderer (No Tinker Dependency)

**Files:** `w8_rl/tinker/types.py`, `w8_rl/tinker/renderer.py`, `w8_rl/tinker/ray_utils.py`

### Step 1.1: Create types.py

```python
# w8_rl/tinker/types.py
from dataclasses import dataclass, field
from typing import TypeAlias, List, Dict, Any

Action: TypeAlias = list[int]
Logprobs: TypeAlias = list[float]
Metrics: TypeAlias = dict[str, float | int]
Logs: TypeAlias = dict[str, str | int | float]

@dataclass
class StopCondition:
    max_tokens: int = 512
    stop_sequences: List[str] = field(default_factory=list)
    include_stop_sequence: bool = True

@dataclass
class StepResult:
    reward: float
    episode_done: bool
    next_observation: Any  # tinker.ModelInput (deferred)
    next_stop_condition: StopCondition
    metrics: Metrics = field(default_factory=dict)
    logs: Logs = field(default_factory=dict)

# ... rest of types
```

### Step 1.2: Create ray_utils.py

```python
# w8_rl/tinker/ray_utils.py
import asyncio
import ray

DEFAULT_RAY_TIMEOUT_S = 300.0

async def await_ray(obj_ref, timeout_s: float = DEFAULT_RAY_TIMEOUT_S):
    loop = asyncio.get_event_loop()
    async def _get():
        return await loop.run_in_executor(None, ray.get, obj_ref)
    return await asyncio.wait_for(_get(), timeout=timeout_s)
```

### Step 1.3: Create renderer.py

```python
# w8_rl/tinker/renderer.py
class W8RLRenderer:
    def __init__(self, tokenizer=None):
        self._tokenizer = tokenizer

    def obsref_to_observation(self, obs_ref, task_payload):
        messages = self._build_messages(obs_ref, task_payload)
        if self._tokenizer:
            return self._tokenizer.apply_chat_template(messages, tokenize=True)
        return {"mock_tokens": messages}

    def tokens_to_action(self, tokens):
        import json
        if self._tokenizer:
            raw_text = self._tokenizer.decode(tokens)
        else:
            raw_text = str(tokens)

        if raw_text.strip().startswith("<action>"):
            return raw_text

        payload = {"type": "submit", "content": raw_text}
        return f"<action>{json.dumps(payload)}</action>"
```

### Step 1.4: Unit Tests (No Tinker Required)

```python
# tests/tinker/test_renderer.py
def test_tokens_to_action_wraps_in_action_tags():
    renderer = W8RLRenderer(tokenizer=None)
    result = renderer.tokens_to_action([1, 2, 3])
    assert result.startswith("<action>")
    assert '"type":"submit"' in result or '"type": "submit"' in result
```

---

## Phase 2-5: See full implementation plan in code

(Remaining phases follow the same pattern as documented earlier)

---

# Lint Rules

## Lint 1: TinkerEnvAdapter Must Wrap EnvActor Directly

```python
# tests/lint/test_tinker_env_adapter_wraps_envactor.py
def test_tinker_env_adapter_wraps_envactor_directly():
    """TinkerEnvAdapter must wrap EnvActor directly, not through SkyRL."""
    source = Path("w8_rl/tinker/env_adapter.py").read_text()
    assert "reset_external" in source, "Must call EnvActor.reset_external"
    assert "step_external" in source, "Must call EnvActor.step_external"
    assert "RayBackedTextEnv" not in source, "Must not wrap RayBackedTextEnv"
    assert "BaseTextEnv" not in source, "Must not wrap BaseTextEnv"
```

## Lint 2: Renderer Must Emit Valid Action Format

```python
# tests/lint/test_tinker_renderer_action_format.py
def test_renderer_emits_valid_action_format():
    """Renderer must emit <action>{"type":"submit",...}</action> format."""
    source = Path("w8_rl/tinker/renderer.py").read_text()
    assert "<action>" in source, "Must emit <action> wrapper"
    assert '"type"' in source or "'type'" in source, "Must include type field"
    assert "submit" in source, "Must support submit action type"
```

## Lint 3: No EnvActorBase.remote

```python
# tests/lint/test_tinker_no_envactorbase_remote.py
def test_no_envactorbase_remote():
    """Must use EnvActor (Ray actor), NOT EnvActorBase."""
    import glob
    for path in glob.glob("w8_rl/tinker/**/*.py", recursive=True):
        source = Path(path).read_text()
        assert "EnvActorBase.options" not in source
        assert "EnvActorBase.remote" not in source
```

## Lint 4: No env_actor_pool (Single-Use Policy)

```python
# tests/lint/test_tinker_no_pooling.py
def test_no_env_actor_pool():
    """EnvGroupBuilder must not support actor pooling."""
    source = Path("w8_rl/tinker/dataset.py").read_text()
    assert "env_actor_pool" not in source
```

## Lint 5: await_ray Has Timeout

```python
# tests/lint/test_tinker_await_ray_timeout.py
def test_await_ray_has_timeout():
    """await_ray helper must enforce timeout."""
    source = Path("w8_rl/tinker/ray_utils.py").read_text()
    assert "timeout" in source
    assert "wait_for" in source
```

## Lint 6: Task Container Separate from griddly-android-world

```python
# tests/lint/test_tinker_architecture_docs.py
def test_task_container_separate_in_docs():
    """Architecture docs must show task container separate from griddly-android-world."""
    source = Path("TINKER.md").read_text()
    assert "task-{instance_id}" in source or "spawned by EnvActor" in source
```

---

# Testing Strategy

## Level 1: Unit Tests (No External Dependencies)

```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  griddly-ray-worker pytest tests/tinker/test_types.py tests/tinker/test_renderer.py -v
```

## Level 2: Lint Tests (Static Analysis)

```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  griddly-ray-worker pytest tests/lint/test_tinker_*.py -v
```

## Level 3: Integration Tests (Docker Stack Required)

```bash
./scripts/run_design2code_tinker.sh --dry-run

docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  griddly-ray-worker pytest tests/tinker/test_integration.py -v -m integration
```

## Level 4: Tinker API Tests (API Key Required)

```bash
export TINKER_API_KEY='your-api-key'
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  -e TINKER_API_KEY="${TINKER_API_KEY}" \
  griddly-ray-worker pytest tests/tinker/test_tinker_api.py -v -m tinker
```

## Level 5: End-to-End Training (Full Stack)

```bash
./scripts/run_design2code_tinker.sh design2code_0000 --episodes 1 --model Qwen/Qwen2.5-7B-Instruct
```
