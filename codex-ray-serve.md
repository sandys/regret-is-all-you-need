# Proposal (Final): Ray‑Native Core + OpenEnv via Ray Serve + SkyRL External‑Policy Only

## Executive Summary
- **OpenEnv** stays HTTP‑based and is hosted **inside Ray** using **Ray Serve + FastAPI ingress**.
- **SkyRL** is **independent of OpenEnv** and connects **directly to EnvActor via Ray**.
- **Only external‑policy mode is supported** for SkyRL (this guarantees commercial compatibility).
- Rollout algorithms (scheduler/horizon/early‑stop) are **wired into the SkyRL adapter** so OpenHands eval still reflects W8‑RL’s core advantage.

---

## Goals
1. **Commercial OpenEnv compatibility** without losing Ray distribution.
2. **Commercial SkyRL compatibility** with external‑policy mode only.
3. **Ray‑based scale‑out** as the default runtime (Ray Serve + Ray actors).
4. Preserve rollout algorithms as a differentiator even during OpenHands eval.
5. Keep the emulator pool outside Ray and preserve CDP‑streamed rewards.

## Non‑Goals
- No RL training loop changes in this phase.
- No replacement of the existing Ray rollout path.

---

## Architecture (Target)

### A) OpenEnv (HTTP, Ray Serve)
- OpenEnv server is a **FastAPI app deployed in Ray Serve**.
- It preserves **OpenEnv HTTP semantics** exactly (reset/step/state/close; schemas unchanged).
- Each HTTP session maps to a **single EnvActor**.
 - **OpenEnv client compatibility requirement:** requests MUST match `openenv_core.HTTPEnvClient` expectations (no extra required fields).
 - **Single‑session per server instance** is required for commercial compatibility because the emulator resets are single‑tenant.
   Scale‑out is achieved by running **multiple OpenEnv server instances**, each bound to its own EnvActor/emulator.
   Multi‑session on one endpoint would require a custom client and **must not** be marketed as OpenEnv‑compatible.

**Flow**
```
OpenEnv HTTP Client → Ray Serve (FastAPI ingress)
                  → SessionManager → EnvActor
```

**OpenEnv API contract (must match openenv_core client):**
- `POST /reset` accepts `{instance_id, problem_statement}` (no session_id/epoch/step_id required)
- `POST /step` accepts **only** action fields (`type`, `path`, `query`, `content`, `command`)
- `GET /state` returns `W8RLState`
- `POST /close` closes server‑side session
- WebSocket `/step` required for streaming (HTTP fallback allowed)

Session/epoch/step tracking must be **server‑side only** (client must not be required to send them).

**How to run (OpenEnv path)**
1) Start the Ray Serve OpenEnv server (inside Docker):
   ```bash
   docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
     serve run w8_rl.openenv.serve_app:deployment
   ```
2) Use the OpenEnv client to run a task (inside Docker):
   ```bash
   docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
     python -c "from w8_rl.openenv import W8RLEnvClient, W8RLAction; \
client=W8RLEnvClient(base_url='http://ray-head:8000'); \
obs=client.reset(instance_id='design2code_0000'); \
res=client.step(W8RLAction(type='noop')); \
print(res)"
   ```
**Requirement:** No code should call EnvActor directly in this path.

**Design2Code policy flow (OpenEnv + OpenHands)**
1) OpenHands generates HTML (one‑shot) using the Design2Code task prompt + reference image.
2) The OpenEnv client submits HTML via `W8RLAction(type="submit", content=html)`.
3) The OpenEnv server forwards to EnvActor external path (or Design2Code evaluator) and returns reward bundle.

**Design2Code requirement for EnvActor path:**  
EnvActor must accept a **submit** action with HTML payload and invoke the Design2Code evaluation flow (RewardCollector + emulator + ChromiumRL signals). This requires:
- ActionType to include `SUBMIT`
- ActionSpec to carry HTML payload (content or metadata)
- `_parse_action_string` to parse `<action>{...json...}</action>` and map to SUBMIT

### B) SkyRL (Python, Ray‑native, external‑policy only)
- **No OpenEnv dependency.**
- SkyRL `BaseTextEnv` is a **direct Ray proxy** to EnvActor.
- External policy provides actions via `BaseTextEnv.step(action)`.

**Flow**
```
SkyRL policy (OpenHands or any SkyRL policy)
  → BaseTextEnv.step(action)
  → EnvActor.step_external(action)
  → Emulator/CDP → task container → reward
```

**How to run (SkyRL path)**
1) Run SkyRL external‑policy adapter with OpenHands policy (inside Docker):
   ```bash
   docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
     python -m w8_rl.skyrl.stub_runner \
       --task design2code_0000 \
       --episodes 5 \
       --policy openhands \
       --output /tmp/skyrl_results.jsonl
   ```
**Requirement:** No code should call EnvActor directly; only the SkyRL adapter may call EnvActor.step_external.

**Design2Code policy flow (SkyRL + OpenHands)**
1) OpenHands runs inside the SkyRL stub runner and produces HTML.
2) The SkyRL adapter sends `<action>{\"type\":\"submit\",\"content\":\"...\"}</action>` to EnvActor.
3) EnvActor performs Design2Code evaluation (RewardCollector + emulator + ChromiumRL) and returns reward.

### C) Emulator Pool (outside Ray)
- Emulator containers remain outside Ray and are managed by EnvActor.
- Rewards continue to stream via CDP.

---

## Containerization (Required Split)

### 1) w8‑rl Core (Ray + EnvActors)
- Runs Ray head/worker.
- Manages task containers + emulator pool.
- Exposes EnvActor external stepping API.

### 2) SkyRL Stub Adapter (Policy Client)
- Runs OpenHands as the policy.
- Connects to w8‑rl core via Ray.
- Produces reward curves without training.

### 3) Task Containers (SWE‑bench / Design2Code)
- Each task runs in its own Docker container.
- w8‑rl launches and manages them.
- Future: allow prebuilt images.

**Design2Code requirement:** external‑policy paths (SkyRL/OpenEnv) must start the task container before reset, using the same mechanism as TaskExecutor.
**Exception (flagged):** allow **pre‑started container mode** via explicit flag/env (default OFF). When enabled, caller must supply `serve_url` and `serve_port` in task payload.

---

## EnvActor API Additions (Required)
To support SkyRL external‑policy mode, EnvActor must expose a **synchronous stepping path** that bypasses the async router queues.

**Required methods (sync path):**
- `reset_external(task_payload) -> (obs_ref, epoch, step_id)`
- `step_external(action, epoch, step_id) -> (obs_ref, reward, done, info)`
- `close_external()`

**Important:** This is **not just additive**; it is a **parallel execution path** inside EnvActor. It must:\n
1) validate epoch/step_id\n
2) execute the action via CDP\n
3) capture observation + reward\n
4) return an **ObsRef** synchronously (not push to router)\n
5) leave existing async rollout path unchanged

**Observation format decision (canonical):**\n
`ObsRef` (from `w8_rl/rollout/messages.py`) is the **single internal observation type**. Adapters convert:\n
- ObsRef → `W8RLObservation` for OpenEnv\n
- ObsRef → `ConversationType` for SkyRL\n
ObsRef fields must be preserved in adapter metadata (`screenshot_path`, `url`, `signals`, `dom_ref`).

**OpenEnv note:** server tracks epoch/step_id internally; clients must not be required to pass them.

---

## Rollout Algorithms Applied During SkyRL/OpenHands Eval
The SkyRL adapter **must** reuse rollout policies:
- **Task scheduling** (`w8_rl/rollout/schedulers/`)
- **Horizon policy** (`w8_rl/rollout/horizon.py`)
- **Early stop** (`w8_rl/rollout/early_stop.py`)

**Adapter behavior**
- At `init()` → scheduler selects next task.
- On each step → horizon + early‑stop applied.
- Episode ends when either reward signals done, early‑stop triggers, or horizon reached.

This ensures OpenHands eval reflects W8‑RL’s rollout advantage.

**Task startup requirement:** the SkyRL adapter must ensure task containers are running (via TaskExecutor/EnvMaster) before calling EnvActor.reset_external.
If pre‑started mode is enabled, the adapter must skip container startup and require `serve_url`.

---

## Conformance Checklists (Mandatory)

### OpenEnv Conformance
1. Server subclass: `openenv_core.Environment`.
2. Client subclass: `openenv_core.HTTPEnvClient`.
3. Models are `pydantic.BaseModel` (no dataclasses).
4. `Observation` has no reward/done; `StepResult` does.
5. Endpoints: `POST /reset`, `GET /state`, `POST /close`, `step` via WebSocket.
6. `openenv.yaml` schema is valid and discoverable.
7. `from_docker_image()` + `base_url` constructor both work.
8. No Ray‑specific client requirement.
9. **Compatibility pin**: document OpenEnv spec version and any referenced OpenEnv commit/tag.

### SkyRL Conformance
1. `BaseTextEnv` implements init/step/close/get_metrics/aggregate_metrics.
2. `BaseTextEnvStepOutput` is TypedDict with required fields.
3. `ConversationType` uses OpenAI‑style messages.
4. `BaseTextEnv.__init__` sets `turns` and `max_turns`.
5. `init_tool_groups()` exists (even if no‑op).
6. Actions parsed from `<action>...</action>` tags.
7. `step(action)` calls EnvActor.step_external with epoch/step_id.
8. **Compatibility pin**: document SkyRL BaseTextEnv version (commit SHA from docs).
9. **ObsRef adapter mapping**: SkyRL must convert ObsRef → ConversationType and preserve ObsRef fields in metadata.

---

## Conformance as Lint Tests (Required)

### OpenEnv Lints
- `tests/lint/test_openenv_models.py` (pydantic models + StepResult semantics)
- `tests/lint/test_openenv_endpoints.py` (routes + WebSocket)
- `tests/lint/test_openenv_yaml.py` (openenv.yaml schema)
- `tests/lint/test_openenv_client.py` (from_docker_image + base_url)
- `tests/lint/test_openenv_version_pin.py` (OpenEnv spec/version pin exists in docs/config)
- `tests/lint/test_openenv_http_contract.py`:
  - `/reset` request schema uses `instance_id`/`problem_statement` (no required session_id/epoch/step_id)
  - `/step` request schema matches `W8RLAction` fields only
  - `/step` response contains `{observation, reward, done}` only
  - single‑session semantics (no required session_id in requests)

### SkyRL Lints
- Extend `tests/lint/test_skyrl_interface.py`:
  - TypedDict output
  - turns/max_turns
  - init_tool_groups
  - action parsing function exists
- New `tests/lint/test_skyrl_external_policy.py`:
  - `step()` calls EnvActor.step_external
  - epoch/step_id are passed and incremented
- New `tests/lint/test_obsref_adapters.py`:
  - SkyRL adapter exposes ObsRef → ConversationType converter
  - OpenEnv adapter exposes ObsRef → W8RLObservation converter
  - Both adapters preserve ObsRef fields in metadata (`screenshot_path`, `url`, `signals`, `dom_ref`)
- New `tests/lint/test_task_container_startup.py`:
  - SkyRL adapter uses TaskExecutor or EnvMaster to start task containers for external-policy runs
  - OpenEnv SessionManager uses TaskExecutor/EnvMaster (no direct EnvActor-only flow)
  - Pre‑started container flag exists and defaults to OFF
  - When flag is ON, adapter requires `serve_url` in task payload
- `tests/lint/test_skyrl_version_pin.py` (SkyRL BaseTextEnv version pin exists in docs/config)

### EnvActor External API Signature Lints
- New `tests/lint/test_envactor_external_api.py`:
  - `EnvActor.reset_external(self, task_payload, ...)` exists and returns `(obs_ref, epoch, step_id)`
  - `EnvActor.step_external(self, action, epoch, step_id, ...)` exists and returns `(obs_ref, reward, done, info)`
  - `EnvActor.close_external(self, ...)` exists
  - Signatures must include `epoch` and `step_id` parameters for external stepping
  - Ensure sync path bypasses router submission (no `submit_observation` in sync method body)

### Reference Policy Runner Lints (OpenHands Stub)
- New `tests/lint/test_skyrl_stub_runner.py`:
  - `w8_rl/skyrl/stub_runner.py` exists (or documented module path)
  - CLI exposes `--task`, `--episodes`, `--policy` (default: `openhands`), `--output`
  - Runner writes reward curves in JSONL/CSV (verify filename patterns or writer function names)
  - Runner uses SkyRL BaseTextEnv external-policy path (no InferenceRouter usage)

### Ray Scale‑Out Lints
- `tests/lint/test_ray_required.py`:
  - OpenEnv server must use Ray Serve (`@serve.deployment` + `@serve.ingress`).
  - Ray init uses `address=\"auto\"` (no silent local fallback).
  - SkyRL adapter uses Ray actor handles (no direct local env instantiation).

---

## Metrics / Reward Curves (No Training)
SkyRL stub should emit:
- step_reward
- episode_return
- success/fail
- episode_len
- early_stop / horizon hit

Output formats: JSONL + CSV.

---

## Risks & Mitigations
- **Ray Serve WebSocket**: validate early; if blocked, keep standalone FastAPI server as fallback.
- **Session leaks**: explicit close + TTL cleanup.
- **Epoch/step mismatches**: adapter enforces validation on every step.
- **EnvActor sync path complexity**: treat as real internal change, not just additive.
- **Task containers not started in external-policy mode**: enforce TaskExecutor/EnvMaster usage via lint + tests.
 - **OpenEnv multi‑session temptation**: prevent in lint + docs; scale by running multiple single‑session servers.

---

## Known Gaps to Address (Implementation Blockers)
These are current gaps in the codebase relative to this spec. They must be fixed before claiming commercial compatibility.

1) **OpenEnv Ray Serve HTTP contract mismatch (High)**  
   - Ray Serve endpoints currently require `session_id/epoch/step_id` and `task_id`, which breaks `openenv_core.HTTPEnvClient`.  
   - Fix: make `/reset` accept `{instance_id, problem_statement}` and `/step` accept only `W8RLAction` fields.

2) **Missing OpenEnv /state + WebSocket /step in Ray Serve (High)**  
   - Ray Serve app currently exposes only HTTP `/reset`, `/step`, `/close`.  
   - Fix: add `/state` and WebSocket `/step` to maintain OpenEnv compatibility.

3) **Task container startup missing in external‑policy path (High)**  
   - SessionManager currently creates EnvActors directly and does not start task containers.  
   - Fix: require TaskExecutor/EnvMaster to start task container before `reset_external`.

4) **Container hostname mismatch for external-policy path (High)**  
   - Task containers run as `task-{instance_id}`, but EnvActor resolves `http://{task_id}`.  
   - Fix: either pass explicit `serve_url` in payload or standardize naming in one place.

5) **SkyRL sync path uses `get_event_loop().run_until_complete` (Medium)**  
   - This is unstable in Python 3.12 and inside running loops.  
   - Fix: replace with a safe async bridge helper.

6) **Rollout algorithms not wired into SkyRL adapter (Medium)**  
   - Scheduler/horizon/early‑stop are declared but not used.  
   - Fix: instantiate and enforce them in `init()` and `step()`.

7) **SkyRL action format not fully supported (Medium)**  
   - `<action>{...json...}</action>` is not parsed; defaults to NOOP.  
   - Fix: extend action parser to extract JSON inside action tags.

8) **Stub runner not OpenHands-based (Low)**  
   - Current stub uses a dummy policy and lacks `--policy` flag.  
   - Fix: add OpenHands integration and expose `--policy` (default: openhands).

---

## Decision Summary
- OpenEnv: HTTP over Ray Serve, strict spec compliance.
- SkyRL: Ray‑native external‑policy only (commercial compatibility).
- Rollout algorithms remain active during OpenHands eval via adapter.
