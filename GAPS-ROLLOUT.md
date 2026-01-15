# GAPS-ROLLOUT.md: Analysis of v8.3 Implementation

> **Status:** ❌ FAILED
> **Date:** 2026-01-14
> **Reviewer:** Opencode Systems Analysis

This document details the discrepancies between the architectural specification in `ROLLOUT.md` and `SPEC-ROLLOUT.md` and the actual codebase.

---

## 1. NodeManager Architecture (Critical Breakdown) - ❌ FAIL

**Status:**
*   **FastAPI Daemon Exists:** `swe_rl/nodemanager` package is implemented.
*   **Legacy Code Removed:** `swe_rl/rollout/node_manager.py` is deleted.
*   **Coordinator Broken:** `swe_rl/rollout/coordinator.py` **still imports and uses the deleted NodeManager class**.
    *   Imports `from swe_rl.rollout.node_manager import NodeManager`.
    *   Calls `NodeManager.options(...).remote(...)`.

**Impact:**
The system is statically broken and will crash on startup. The refactoring is incomplete.

## 2. Config Cleanup - ✅ FIXED

**Status:**
*   `RolloutConfig` (`swe_rl/rollout/config.py`) has been cleaned up.
*   Deprecated fields (`node_manager_enabled`, etc.) have been removed.
*   New fields (`scheduler_type`, `horizon_policy`, `max_steps`, etc.) from `SPEC-ROLLOUT.md` are present.

**New Issue:**
Since `config.py` *removed* the deprecated fields, but `coordinator.py` (which is stale) *uses* them, the coordinator is now broken in **two ways**:
1.  Import error (`node_manager`).
2.  Attribute error (`config.node_manager_enabled` missing).

## 3. Scheduler Implementation - ✅ PARTIAL

**Status:**
*   Schedulers (`FifoScheduler`, `ShdsScheduler`) exist in `swe_rl/rollout/schedulers/`.
*   Policies (`HorizonPolicy`) exist in `swe_rl/rollout/horizon.py`.
*   `EnvMaster` uses them.

**Integration Issue:**
*   `EnvMaster` expects `HorizonPolicy.get_max_steps` to accept `task_stats`. This needs verification against the actual signature in `horizon.py`.

---

## Summary Scorecard

| Component | Status | Notes |
| :--- | :--- | :--- |
| **Distributed Scaling** | ❌ FAIL | Coordinator crashes on startup (ImportError + AttributeError). |
| **RL Training** | ✅ PASS | Reward logic is wired up. |
| **Performance** | ✅ PASS | Multi-queue system via OperationDispatcher is correct. |
| **Observability** | ❌ FAIL | New FastAPI daemon exists but is unused. |
| **Scheduling** | ⚠️ PARTIAL | New schedulers implemented, but system won't start to use them. |

## Recommendation

**Do not merge.** The codebase is in an inconsistent state.
1.  **Rewrite `RolloutCoordinator`:** Remove legacy `NodeManager` logic, use `swe_rl.nodemanager.client`.
2.  **Verify `EnvMaster`:** Ensure horizon policy calls match the defined interface.
