# TINKER-GAPS.md

Date: 2026-01-24
Scope: Re-review of `TINKER.md` after stated updates

## Verdict
Most prior gaps are fixed, but **spec still contains contradictions and missing build/runtime details** that will mislead implementers or cause runtime failures.

---

## Remaining Gaps (Post-update)

### 1) Renderer snippet contradicts Action Format Contract (HIGH)
- **Early snippet** shows `tokens_to_action()` returning `tokenizer.decode(tokens)`.
- **Action Format Contract** requires `<action>{"type":"submit","content":...}</action>`.
- **Impact:** if implementers copy the early snippet, EnvActor will parse NOOP and submit never happens.
- **Fix:** update the earlier renderer snippet to match the contract.

### 2) Architecture diagram misplaces task container (HIGH)
- Diagram shows “Task Container + Android Emulator + WootzApp Browser” inside `android-world`.
- Reality: **task container is separate**, launched by EnvActor on Docker network.
- **Impact:** false mental model → incorrect implementation wiring.
- **Fix:** separate task container box in diagram and text.

### 3) “Single-use envs” conflicts with `env_actor_pool` parameter (MEDIUM)
- Spec says “Single‑Use Envs (No Pooling)”, but `W8RLEnvGroupBuilder` signature still includes `env_actor_pool`.
- **Impact:** ambiguity; implementers may reuse actors anyway.
- **Fix:** remove `env_actor_pool` from spec or explicitly forbid non‑None usage.

### 4) Docker build path for `tinker` not specified (MEDIUM)
- Spec lists `tinker` as optional dependency, but does not state how the **ray‑worker** image installs it.
- **Impact:** container runs without tinker, scripts fail at import.
- **Fix:** add explicit Docker/uv install step in build instructions.

### 5) `await_ray()` helper lacks timeout policy (MEDIUM)
- Helper uses `run_in_executor(ray.get)` with no timeout.
- **Impact:** hangs if Ray call stalls; violates general timeout hygiene elsewhere.
- **Fix:** document a timeout wrapper (e.g., `asyncio.wait_for`).

---

## Recommended Spec Fixes

1) Align **renderer snippet** with submit action contract.
2) Correct **diagram** to show task container separate from android-world.
3) Clarify **no pooling** (remove or forbid `env_actor_pool`).
4) Add **container install step** for `tinker` dependency.
5) Add **timeout policy** to `await_ray()` helper.

---

## Suggested Lints

1) Renderer must emit `<action>` + `"type":"submit"`.
2) Tinker spec must not mention `env_actor_pool` (or must state `None`).
3) Diagram/text must state task container separate from android-world.
4) Docker build must install `tinker` (lint Dockerfile/README instructions).
5) await_ray helper must use timeout wrapper.
