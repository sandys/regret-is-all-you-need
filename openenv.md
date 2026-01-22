# W8-RL Multi-Framework Compatibility Specification

## Overview

This document specifies how W8-RL will support three RL frameworks:
1. **OpenEnv** (meta-pytorch spec) - universal environment interface
2. **SkyRL BaseTextEnv** - for text-based RL training
3. **OpenSpiel** (future) - for game-theoretic/multi-agent research

---

## Architecture

Each framework uses a different action representation:

| Framework | Action Type | Abstraction Level |
|-----------|-------------|-------------------|
| **BaseTextEnv** | Raw text strings | Highest (LLM output) |
| **OpenEnv** | Structured objects | Mid (W8RLAction) |
| **OpenSpiel** | Integer IDs | Lowest (discrete) |

### Current Architecture (Layered Wrapping)

**Current code** uses layered wrapping:
```
SWEBenchOpenEnv → SWEBenchSkyRLEnv → SWEBenchVisualEnv
     (OpenEnv)       (BaseTextEnv)        (Core)
```

This is the actual implementation in `w8_rl/skyrl/env/`:
- `SWEBenchOpenEnv` wraps `SWEBenchSkyRLEnv`
- `SWEBenchSkyRLEnv` wraps `SWEBenchVisualEnv`

### Proposed Architecture (Direct Wrapping)

For better separation of concerns, adapters **should** wrap core directly:

```
                    ┌─────────────────────────────────────┐
                    │    SWEBenchVisualEnv (Core)         │
                    │    - Async, Docker-based            │
                    │    - Accepts dict actions           │
                    └─────────────┬───────────────────────┘
                                  │
          ┌───────────────────────┼───────────────────────┐
          │                       │                       │
          ▼                       ▼                       ▼
┌─────────────────────┐ ┌─────────────────────┐ ┌─────────────────────┐
│   W8RLSpielGame     │ │   W8RLEnvironment   │ │ SWEBenchSkyRLEnv    │
│   (OpenSpiel)       │ │   (OpenEnv)         │ │ (BaseTextEnv)       │
│                     │ │                     │ │                     │
│ apply_action(int)   │ │ step(W8RLAction)    │ │ step(str)           │
│ legal_actions()     │ │ reset()             │ │ init(ConversationType)
│ is_terminal()       │ │ state() method      │ │ get_metrics()       │
└─────────┬───────────┘ └─────────┬───────────┘ └─────────────────────┘
          │                       │
          ▼                       ▼
┌─────────────────────┐ ┌─────────────────────┐
│      Shimmy         │ │  SkyRL OpenEnv      │
│ (OpenSpiel → Gym)   │ │  Wrapper            │
│    [optional]       │ │  (→ BaseTextEnv)    │
└─────────────────────┘ └─────────────────────┘
```

**Why direct wrapping is preferred:**
- Each adapter has independent access to core's dict-based interface
- No coupling between OpenEnv and BaseTextEnv implementations
- OpenSpiel can wrap core without going through text layer
- Easier to test and maintain each adapter independently

**Migration required:** Refactor `SWEBenchOpenEnv` to wrap `SWEBenchVisualEnv` directly instead of `SWEBenchSkyRLEnv`

---

## Implementation Phases

| Phase | Framework | Status | Priority |
|-------|-----------|--------|----------|
| 1 | OpenEnv + BaseTextEnv | Planned | High |
| 2 | OpenSpiel | Future | Medium |

---

## Phase 1: OpenEnv + BaseTextEnv

### Layer 1: OpenEnv (meta-pytorch spec)

**CRITICAL: OpenEnv Architecture**

OpenEnv uses a **client/server architecture**:
- **Server** (`W8RLEnvironment`): Runs inside Docker container, exposes WebSocket/HTTP
- **Client** (`W8RLEnvClient`): Used by training loop, connects to server
- `from_docker_image()` is a **client-side** helper that spins up container and connects

**Canonical Base Classes (must subclass these)**:
```python
# NOTE: Package is openenv_core (underscore), not openenv.core (dot)
from openenv_core import HTTPEnvClient  # Client base (NOT "EnvClient")
from openenv_core import Environment    # Server base
from openenv_core import Action, Observation, State, StepResult  # Data types
```

**Data Model (per OpenEnv spec)**:
- `Observation` is a pydantic.BaseModel subclass - does **NOT** contain reward/done
- `StepResult` contains `(observation, reward, done)` as separate fields
- `state()` is a **method** (not property) returning episode metadata
- Models use `pydantic.BaseModel` with `Field()` for validation (NOT standard dataclasses)

| Component | OpenEnv Base | Role | Description |
|-----------|--------------|------|-------------|
| `W8RLEnvironment` | `Environment` | **Server (Docker)** | reset/step/state()/close |
| `W8RLEnvClient` | `HTTPEnvClient` | **Client (Trainer)** | from_docker_image(), base_url, WebSocket |
| `W8RLObservation` | `Observation` | Data | content, metadata (**NO** reward/done) |
| `W8RLStepResult` | `StepResult` | Data | observation, reward, done (separate) |
| `W8RLAction` | `Action` | Data | type, path, query, content, command |
| `W8RLState` | `State` | Data | episode_id, step_count, instance_id |

**Client Connection Semantics (per OpenEnv spec)**:

`EnvClient` connects to the environment server via two methods:

1. **`from_docker_image(image_name)`** - Spins up container and resolves endpoint automatically:
   ```python
   client = W8RLEnvClient.from_docker_image("w8-rl-openenv:latest")
   # Internally: starts container, waits for health, gets base_url
   ```

2. **`base_url` constructor parameter** - Connect to existing server:
   ```python
   client = W8RLEnvClient(base_url="http://localhost:8765")
   # Or with explicit host/port:
   client = W8RLEnvClient(base_url=f"http://{host}:{port}")
   ```

The `base_url` must point to the FastAPI server's root endpoint. The client uses this to construct endpoint URLs:

**Endpoint Paths (per OpenEnv convention)**:
| Method | Transport | Endpoint | Description |
|--------|-----------|----------|-------------|
| `reset()` | HTTP POST | `{base_url}/reset` | Initialize new episode |
| `step()` | WebSocket | `{base_url}/step` | Execute action, receive observation |
| `state()` | HTTP GET | `{base_url}/state` | Get current episode state |
| `close()` | HTTP POST | `{base_url}/close` | Clean up resources |

**Action Mapping (W8RLAction → SWEBenchVisualEnv dict)**:

| W8RLAction.type | W8RLAction Fields Used | Core Dict Format |
|-----------------|------------------------|------------------|
| `"read"` | `path` | `{"type": "read", "path": path}` |
| `"search"` | `query`, `path` (optional) | `{"type": "search", "query": query, "path": path}` |
| `"edit"` | `path`, `content` | `{"type": "edit", "path": path, "content": content}` |
| `"exec"` | `command` | `{"type": "exec", "command": command}` |
| `"submit"` | (none) | `{"type": "submit"}` |

**Implementation Note**: `W8RLAction.to_dict()` method handles this conversion:
```python
def to_dict(self) -> Dict[str, Any]:
    return {k: v for k, v in {
        "type": self.type,
        "path": self.path,
        "query": self.query,
        "content": self.content,
        "command": self.command,
    }.items() if v is not None}
```

**State Extension Note**: `W8RLState` adds `instance_id` beyond the base `State` fields (`episode_id`, `step_count`). When subclassing OpenEnv's `State`, use multiple inheritance with pydantic's `BaseModel` (first) and OpenEnv type (second):
```python
from pydantic import BaseModel, Field
from openenv_core import State as OpenEnvState

class W8RLState(BaseModel, OpenEnvState):
    # BaseModel must come FIRST for proper __init__ handling
    instance_id: str = Field(..., description="SWE-bench instance ID")
```

**OpenEnv Package Structure (required)**:
```
w8_rl/openenv/
├── models.py              # W8RLAction, W8RLObservation, W8RLState
├── client.py              # W8RLEnvClient (subclass EnvClient)
├── openenv.yaml           # Environment manifest (REQUIRED - see schema below)
├── pyproject.toml         # Dependencies
└── server/
    ├── environment.py     # W8RLEnvironment (subclass Environment)
    ├── app.py             # FastAPI application
    └── Dockerfile
```

**Design2Code OpenEnv Integration (implemented)**:

Design2Code now has a dedicated OpenEnv server env and a core env wrapper:
- Core env: `w8_rl/env/design2code_env.py` (TaskExecutor + RewardCollector)
- OpenEnv server: `w8_rl/openenv/server/design2code_environment.py`
- Server selector: `w8_rl/openenv/server/app.py` uses `W8RL_TASK_TYPE=design2code`

**Required environment variables**:
- `W8RL_TASK_TYPE=design2code` (selects Design2Code env)
- `W8RL_CDP_URL=http://android-world:9224` (CDP bridge for emulator)
- `W8RL_D2C_OFFICIAL_EVAL=1` (optional; forces official Design2Code eval mode)

**OpenEnv client runtime contract**:
`W8RLEnvClient` implements the abstract OpenEnv client methods:
- `_step_payload(action)` → `dict` (serialized OpenEnv action)
- `_parse_result(payload)` → `W8RLStepResult`
- `_parse_state(payload)` → `W8RLState`

These must exist or the OpenEnv client is abstract and cannot be instantiated.

**openenv.yaml Schema (matching echo_env reference)**:
```yaml
# Required by OpenEnv CLI tooling for discovery and launch
# Schema follows meta-pytorch/OpenEnv/envs/echo_env/openenv.yaml
spec_version: 1              # Integer version (not string)
name: w8-rl                  # Environment name
type: space                  # Environment type (OpenEnv convention)
runtime: fastapi             # Runtime type (fastapi, not "docker")
app: server.app:app          # FastAPI app module path (module:variable)
port: 8000                   # Server port (8000 is OpenEnv default)
```

This file **must** be at the environment package root for CLI tooling to discover and launch the environment correctly.

**Note**: The `app` field uses Python module path format (`server.app:app`), pointing to the FastAPI `app` variable in `server/app.py`.

### Layer 2: BaseTextEnv (SkyRL spec)

| Component | SkyRL Spec | Description |
|-----------|-----------|-------------|
| `W8RLBaseTextEnv` | BaseTextEnv class | init/step/close, turns, get_metrics |
| `BaseTextEnvStepOutput` | TypedDict | observations, reward, done, metadata, postprocessed_action |
| `ConversationType` | Type alias | `List[{"role": str, "content": str}]` |

**BaseTextEnvStepOutput Fields (per SkyRL)**:
- `observations: ConversationType` - OpenAI-style message list (REQUIRED)
- `reward: float` - Scalar reward (REQUIRED)
- `done: bool` - Episode termination (REQUIRED)
- `metadata: Dict[str, Any]` - Additional info (optional)
- `postprocessed_action: Optional[str]` - Parsed/normalized action (optional)

**Design2Code SkyRL Integration (implemented)**:

Design2Code now has a SkyRL BaseTextEnv wrapper:
- `w8_rl/skyrl/env/design2code_env.py`
- Registry entry: `w8_rl/skyrl/env/__init__.py` with key `design2code`

It exposes Design2Code as a text-based env with OpenAI-style messages.

---

## Commands (OpenEnv + SkyRL)

These commands run inside Docker via the provided scripts. Both scripts start
`ray-head` and `android-world`, then wait for CDP before running the task.

**OpenEnv (Design2Code)**:
```bash
./scripts/run_design2code_openenv.sh design2code_0000 --use-reference-html
```

**SkyRL (Design2Code)**:
```bash
./scripts/run_design2code_skyrl.sh design2code_0000 --use-reference-html
```

Both commands accept extra args after the task id and forward them to the
underlying Python runner.

**Optional dependencies (Design2Code metrics)**:
Install `open_clip` and `pytesseract` in the runner image to enable the full
Design2Code ground-truth metric breakdown (e.g., CLIP/text metrics). Without
these, the reward will still compute, but some semantic metrics will be 0.

**Tool Groups (per SkyRL BaseTextEnv)**:

SkyRL's `BaseTextEnv` includes tool-calling support via `init_tool_groups()`:

```python
# From skyrl_gym/envs/base_text_env.py (line 40)
def init_tool_groups(self, tool_groups: List = []) -> None:
    """Initialize the tool groups for the environment."""
    self.tool_groups = tool_groups
    self.tool_to_toolgroup = {}
    for tool_group in self.tool_groups:
        self.tool_to_toolgroup.update(tool_group.get_tool_to_group_mapping())
```

**W8-RL Tool Group Status**: NOT SUPPORTED (Phase 1)
- W8-RL uses `<action>...</action>` tag parsing instead of SkyRL's ToolGroup system
- Actions are executed directly via `SWEBenchVisualEnv`, not routed through tool groups
- Future: May add ToolGroup adapter if SkyRL tool-calling workflows are needed

Reference: [SkyRL BaseTextEnv source](https://github.com/NovaSky-AI/SkyRL/blob/eb9736a14d53fa29b38df0bd5e461245988cc050/skyrl-gym/skyrl_gym/envs/base_text_env.py#L40)

**Action Parsing Format**:
SkyRL expects actions wrapped in `<action>...</action>` tags:
```
<thought>I need to read the file first.</thought>
<action>{"type": "read", "path": "README.md"}</action>
```
The environment parses the action JSON from within the tags.

---

## Phase 2: OpenSpiel (Hierarchical Actions)

### The Challenge: Infinite → Discrete Action Space

SWE-bench has an **infinite action space** (arbitrary code edits), but OpenSpiel requires a **finite action space** (discrete integer IDs).

### Selected Strategy: Hierarchical Actions

```python
# Hierarchical action space
#
# Level 1: Action type (5 options)
ACTION_TYPES = {
    0: "read",     # Read a file
    1: "search",   # Search for pattern
    2: "edit",     # Edit a file
    3: "exec",     # Run command
    4: "submit",   # Submit solution
}

# Level 2: Parameters (state-dependent, bounded)
#
# For "read" (type 0):
#   - Param: file index from discovered_files list
#   - Max: len(discovered_files), capped at 50
#
# For "search" (type 1):
#   - Param: pattern index from search_patterns list
#   - Max: 20 common patterns + dynamic history
#
# For "edit" (type 2):
#   - Param 1: file index from open_files list
#   - Param 2: edit template ID (insert/replace/delete)
#   - Max: 10 files × 5 templates = 50
#
# For "exec" (type 3):
#   - Param: command index from preset_commands list
#   - Max: 20 preset commands
#
# For "submit" (type 4):
#   - No params (single action)
#
# Total per state: ~50-150 legal actions (bounded, tractable)

class HierarchicalActionSpace:
    """Maps integer action IDs to W8RLAction dicts."""

    def __init__(self):
        self.discovered_files: List[str] = []
        self.search_patterns: List[str] = []
        self.open_files: List[str] = []
        self.preset_commands = [
            "pytest", "python -m pytest", "git diff",
            "git status", "python setup.py test", ...
        ]

    def legal_actions(self, state: "W8RLSpielState") -> List[int]:
        """Return valid action IDs for current state."""
        actions = []
        # Add read actions for discovered files
        for i, f in enumerate(self.discovered_files[:50]):
            actions.append(self._encode(0, i))  # read file i
        # Add search actions
        for i in range(min(20, len(self.search_patterns))):
            actions.append(self._encode(1, i))  # search pattern i
        # ... etc
        return actions

    def decode(self, action_id: int) -> Dict[str, Any]:
        """Convert action ID to W8RLAction dict."""
        action_type, param = self._decode(action_id)
        if action_type == 0:  # read
            return {"type": "read", "path": self.discovered_files[param]}
        elif action_type == 1:  # search
            return {"type": "search", "query": self.search_patterns[param]}
        # ... etc
```

### OpenSpiel Interface Requirements

| Method | Description | W8-RL Implementation |
|--------|-------------|---------------------|
| `current_player()` | Whose turn | Always 0 (single agent) |
| `legal_actions()` | Valid action IDs | Based on current state |
| `apply_action(id)` | Execute action | Map ID → dict, call core |
| `is_terminal()` | Episode done? | Check done flag |
| `returns()` | Player rewards | Return [reward] |
| `observation_tensor()` | State vector | Embed observation text |

---

## Current Gaps

### OpenEnv Layer: Current Implementation vs Target Spec

| OpenEnv Spec Requires | Current Implementation | Status |
|-----------------------|------------------------|--------|
| `reset()` | `init()` | ❌ Wrong name |
| `step(action: Action)` → `StepResult` | `step(action: str)` | ❌ Wrong type & return |
| `state()` method | Missing | ❌ |
| `close()` | `close()` | ✅ |
| `from_docker_image()` client factory | Partial (no WebSocket) | ⚠️ |
| `Observation` (no reward/done) | Not implemented | ❌ |
| `StepResult(obs, reward, done)` | Not implemented | ❌ |
| Client/server WebSocket architecture | In-process only | ❌ |
| Subclass `EnvClient` / `Environment` | Not implemented | ❌ |
| `openenv.yaml` manifest | Not implemented | ❌ |
| `server/` package with FastAPI app | Not implemented | ❌ |

### BaseTextEnv Layer (partially implemented)

| SkyRL Requires | W8-RL Has | Status |
|----------------|-----------|--------|
| `BaseTextEnvStepOutput` TypedDict | dataclass | ❌ |
| `observations: ConversationType` | `Union[str, List[str]]` | ❌ |
| `init(prompt: ConversationType)` | `init(problem_statement: str)` | ❌ |
| `turns` / `max_turns` | Missing | ❌ |
| `get_metrics()` | Missing | ❌ |
| `aggregate_metrics()` | Missing | ❌ |
| `docker_network` = `ray-w8-rl` | `w8-rl-net` | ❌ |

---

## Breaking Changes Analysis

### No Existing Tests Will Break

There are no existing tests that directly test the SkyRL/OpenEnv interfaces.

### Code That Will Need Updates

| File | Breaking Change | Required Update |
|------|-----------------|-----------------|
| `w8_rl/skyrl/generator/swebench_generator.py:187` | `init(str)` → `init(ConversationType)` | Wrap `problem_statement` in list |
| `w8_rl/skyrl/generator/swebench_generator.py:199` | `observations` type change | Update turn dict handling |
| `w8_rl/skyrl/generator/ray_generator.py` | Uses `SWEBenchOpenEnv` | Update `init()` calls |
| `scripts/train_skyrl.py:213` | Uses `SWEBenchSkyRLEnv` | Update `init()` call |
| `scripts/eval_skyrl.py:137` | Uses `SWEBenchGenerator` | No change needed (uses generator) |

### Specific Breaking Changes

#### 1. `init()` Signature Change

**Before:**
```python
prompt, meta = env.init(problem_statement)  # str
```

**After:**
```python
# Must pass ConversationType
prompt_conv: ConversationType = [{"role": "user", "content": problem_statement}]
result_conv, meta = env.init(prompt_conv)  # ConversationType
```

#### 2. `observations` Type Change

**Before:**
```python
step_result.observations  # Union[str, List[str]]
```

**After:**
```python
step_result["observations"]  # ConversationType = [{"role": "user", "content": "..."}]
# TypedDict uses dict access, not attribute access
```

#### 3. `BaseTextEnvStepOutput` → TypedDict

**Before:**
```python
return BaseTextEnvStepOutput(observations=..., reward=..., done=...)  # dataclass
```

**After:**
```python
return BaseTextEnvStepOutput(observations=..., reward=..., done=...)  # TypedDict
# Same construction syntax, but isinstance(result, dict) == True
```

#### 4. Missing `turns`, `max_turns`, `get_metrics()`

**Before:**
```python
env._turn_count  # Private attribute
```

**After:**
```python
env.turns  # Public attribute (SkyRL spec)
env.max_turns
env.get_metrics()
```

---

## Files to Create/Modify

### Phase 1: OpenEnv + BaseTextEnv

| File | Action | Description |
|------|--------|-------------|
| `w8_rl/openenv/__init__.py` | CREATE | Package exports |
| `w8_rl/openenv/models.py` | CREATE | W8RLAction, W8RLObservation, W8RLStepResult, W8RLState (pydantic.BaseModel) |
| `w8_rl/openenv/client.py` | CREATE | W8RLEnvClient (subclass `EnvClient`) |
| `w8_rl/openenv/openenv.yaml` | CREATE | Environment manifest (REQUIRED for OpenEnv) |
| `w8_rl/openenv/server/__init__.py` | CREATE | Server package |
| `w8_rl/openenv/server/environment.py` | CREATE | W8RLEnvironment (subclass `Environment`) |
| `w8_rl/openenv/server/app.py` | CREATE | FastAPI application for WebSocket |
| `w8_rl/openenv/server/Dockerfile` | CREATE | Container for environment server |
| `w8_rl/skyrl/env/base_text_env.py` | REWRITE | TypedDict, ConversationType |
| `w8_rl/skyrl/env/swe_bench_env.py` | MODIFY | Use ConversationType, add metrics |
| `w8_rl/skyrl/env/openenv_wrapper.py` | REFACTOR | Wrap core directly (not SkyRLEnv), fix network |
| `w8_rl/skyrl/register.py` | CREATE | SkyRL registration entrypoint |
| `w8_rl/skyrl/__init__.py` | MODIFY | Add auto-registration import |

### Phase 2: OpenSpiel (Hierarchical Actions)

| File | Action | Description |
|------|--------|-------------|
| `w8_rl/openspiel/__init__.py` | CREATE | Package exports |
| `w8_rl/openspiel/game.py` | CREATE | W8RLSpielGame class |
| `w8_rl/openspiel/state.py` | CREATE | W8RLSpielState class |
| `w8_rl/openspiel/actions.py` | CREATE | HierarchicalActionSpace |
| `w8_rl/openspiel/register.py` | CREATE | OpenSpiel registration |

---

## Test Strategy

### New Test Files to Create

| Test File | Purpose |
|-----------|---------|
| `tests/skyrl/test_base_text_env.py` | Interface contract tests |
| `tests/skyrl/test_swe_bench_env.py` | SWEBenchSkyRLEnv unit tests |
| `tests/skyrl/test_openenv_wrapper.py` | OpenEnv wrapper tests |
| `tests/openenv/test_models.py` | W8RLAction/Observation tests |
| `tests/openenv/test_environment.py` | W8RLEnvironment tests |
| `tests/openspiel/test_actions.py` | Hierarchical action space tests (Phase 2) |

### Interface Contract Tests (No Docker)

```python
# tests/skyrl/test_base_text_env.py
def test_basetextenvstepoutput_is_typeddict():
    """BaseTextEnvStepOutput must be TypedDict, not dataclass."""
    from w8_rl.skyrl.env import BaseTextEnvStepOutput
    assert issubclass(BaseTextEnvStepOutput, dict)

def test_conversationtype_format():
    """ConversationType is List[Message] with role/content keys."""
    from w8_rl.skyrl.env import ConversationType, Message
    msg: Message = {"role": "user", "content": "test"}
    conv: ConversationType = [msg]
    assert conv[0]["role"] == "user"

def test_basetextenv_has_required_methods():
    """BaseTextEnv has init/step/close/get_metrics."""
    from w8_rl.skyrl.env import BaseTextEnv
    assert hasattr(BaseTextEnv, 'init')
    assert hasattr(BaseTextEnv, 'step')
    assert hasattr(BaseTextEnv, 'close')
    assert hasattr(BaseTextEnv, 'get_metrics')
    assert hasattr(BaseTextEnv, 'aggregate_metrics')
```

### Lint Tests to Add

```python
# tests/lint/test_skyrl_interface.py
def test_docker_network_default():
    """Default docker_network must be ray-w8-rl, not w8-rl-net."""
    from w8_rl.skyrl.env.openenv_wrapper import SWEBenchOpenEnv
    import inspect
    sig = inspect.signature(SWEBenchOpenEnv.from_instance)
    default = sig.parameters['docker_network'].default
    assert default == "ray-w8-rl"

def test_basetextenvstepoutput_not_dataclass():
    """BaseTextEnvStepOutput must be TypedDict, not dataclass."""
    from w8_rl.skyrl.env import BaseTextEnvStepOutput
    from dataclasses import is_dataclass
    assert not is_dataclass(BaseTextEnvStepOutput)
```

---

## Summary

### Phase 1: OpenEnv + BaseTextEnv

| Change | Impact |
|--------|--------|
| Create `w8_rl/openenv/` package | OpenEnv compatibility |
| BaseTextEnvStepOutput → TypedDict | SkyRL API compatibility |
| observations → ConversationType | SkyRL expects OpenAI messages |
| init() signature change | ConversationType input |
| Add turns, max_turns, get_metrics() | Required by SkyRL |
| Fix docker_network default | Prevent silent failures |
| Add SkyRL registration | Discoverable by SkyRL |

### Phase 2: OpenSpiel

| Change | Impact |
|--------|--------|
| Create `w8_rl/openspiel/` package | OpenSpiel compatibility |
| Define action vocabulary | Infinite → discrete mapping |
| Implement Game/State classes | OpenSpiel interface |
| Add observation encoding | Tensor format for ML |
| Register with OpenSpiel | Discoverable by OpenSpiel |

---

## Execution Order

1. **Phase 1A**: Create `w8_rl/openenv/` package (OpenEnv layer)
2. **Phase 1B**: Rewrite `w8_rl/skyrl/env/` (BaseTextEnv alignment)
3. **Phase 1C**: Add tests for interface contracts
4. **Phase 1D**: Add lint tests for defaults (docker_network, etc.)
5. **Phase 2**: Create `w8_rl/openspiel/` package (hierarchical actions)

---

## Review Notes

This spec was reviewed against `openenv-gaps.md` (independent developer review).

### First Review - Validated Corrections:
1. ✅ OpenEnv `Observation` does NOT contain reward/done - use separate `StepResult`
2. ✅ `state()` is a method, not property
3. ✅ OpenEnv uses client/server architecture with WebSocket
4. ✅ Added explicit `postprocessed_action` field documentation
5. ✅ Added `<action>...</action>` parsing format documentation
6. ✅ Updated gaps table with accurate OpenEnv requirements

### Second Review - Additional Corrections:
7. ✅ **Architecture mismatch fixed** - Documented current layered architecture vs proposed direct wrapping
   - Current: `SWEBenchOpenEnv → SWEBenchSkyRLEnv → SWEBenchVisualEnv`
   - Proposed: Each adapter wraps core directly

### Second Review - Developer Claims Rejected:
- ❌ Gap 6 (Shimmy misleading): Developer claimed "OpenEnv already provides Gymnasium-style APIs"
  - **Fact**: OpenEnv is *inspired by* Gymnasium but does NOT provide actual Gym APIs
  - Shimmy is correctly shown only under OpenSpiel (for OpenSpiel → Gymnasium conversion)
  - Diagram updated to clarify: "OpenSpiel → Gym [optional]"

### Third Review - Additional Corrections:
8. ✅ **OpenEnv base classes documented** - Added canonical imports (`EnvClient`, `Environment`, etc.)
9. ✅ **Server vs client roles clarified** - Table now shows which runs in Docker vs trainer
10. ✅ **OpenEnv packaging requirements added** - `openenv.yaml`, `server/` directory, FastAPI app
11. ✅ **Shimmy label clarified** - Now shows "OpenSpiel → Gym [optional]"
12. ✅ **Gap table clarified** - Now labeled "Current Implementation vs Target Spec"

### Fourth Review - Additional Corrections:
13. ✅ **openenv.yaml schema documented** - Added required fields (`spec_version`, `name`, `type`, `runtime`, `app`, `port`)
14. ✅ **Pydantic terminology fixed** - Changed "Pydantic dataclass" to "standard Python dataclass" (OpenEnv uses `dataclasses` module)
15. ✅ **Action mapping table added** - Shows W8RLAction fields → SWEBenchVisualEnv dict conversion
16. ✅ **W8RLState extension documented** - Added implementation note about extra fields

### Fourth Review - Developer Claims Initially Rejected (Later Corrected):
- ~~❌ Gap 5 (SkyRL tool-group hooks)~~: **CORRECTED IN SIXTH REVIEW** - Developer was right, I was wrong
  - My search failed because I looked in wrong directory (`skygym/` instead of `skyrl-gym/skyrl_gym/`)
  - See Sixth Review for correction

### Fifth Review - Corrections:
17. ✅ **Pydantic BaseModel confirmed** - Developer was CORRECT: OpenEnv uses `pydantic.BaseModel` with `Field()`, not standard dataclasses
    - Verified via [OpenEnv environment builder docs](https://meta-pytorch.org/OpenEnv/environment-builder/)
    - Fixed all references to say "pydantic.BaseModel" instead of "standard Python dataclass"
18. ✅ **Client connection semantics added** - Added `base_url` parameter documentation and connection examples

### Fifth Review - Already Fixed (Developer Reviewing Stale Version):
- ❌ Gap 1 (openenv.yaml schema): Already fixed in fourth review (lines 160-171)
- ❌ Gap 4 (Action mapping): Already fixed in fourth review (lines 118-138)
- ❌ Gap 5 (W8RLState extension): Already fixed in fourth review (lines 140-145)

### Fifth Review - Claims Initially Rejected (Later Corrected):
- ~~❌ Gap 6 (SkyRL tool-group hooks)~~: **CORRECTED IN SIXTH REVIEW** - Developer was right
  - See Sixth Review for correction and apology

### Sixth Review - Corrections:
19. ✅ **openenv.yaml schema fixed** - Updated to match actual echo_env reference:
    - `spec_version: 1` (integer, not string "0.1")
    - `type: space` (OpenEnv convention, not custom)
    - `runtime: fastapi` (not "docker")
    - `app: server.app:app` (module path format, not nested object)
    - `port: 8000` (OpenEnv default)
20. ✅ **Endpoint paths documented** - Added table showing /reset, /step, /state, /close endpoints with transport types

### Sixth Review - Already Documented:
- ❌ Gap 2 (W8RLState extension): Already documented with pydantic Field() mitigation (lines 158-163)
- ❌ Gap 5 (Spec vs code confusion): Minor documentation preference, current table is adequately labeled

### Sixth Review - CORRECTION (Developer Was Right):
- ✅ Gap 3 (SkyRL tool-group hooks): **DEVELOPER WAS CORRECT**
  - Developer provided exact source: [skyrl_gym/envs/base_text_env.py#L40](https://github.com/NovaSky-AI/SkyRL/blob/eb9736a14d53fa29b38df0bd5e461245988cc050/skyrl-gym/skyrl_gym/envs/base_text_env.py#L40)
  - `init_tool_groups()` method DOES exist in `BaseTextEnv`
  - My previous searches failed because I was looking in `skygym/` not `skyrl-gym/skyrl_gym/`
  - **Apology**: I incorrectly rejected this claim 3 times. The developer was persistent and correct.
21. ✅ **Tool groups documented** - Added section explaining SkyRL's tool-calling support and W8-RL's current non-support

**Sources verified:**
- OpenEnv GitHub (meta-pytorch/OpenEnv) - base classes, package structure, openenv.yaml schema
- OpenEnv echo_env example - openenv.yaml required fields, pydantic models
- [OpenEnv environment builder docs](https://meta-pytorch.org/OpenEnv/environment-builder/) - pydantic.BaseModel usage
- SkyRL OpenEnv example (skyrl.readthedocs.io)
- SkyRL-Gym BaseTextEnv (github.com/NovaSky-AI/SkyRL)
