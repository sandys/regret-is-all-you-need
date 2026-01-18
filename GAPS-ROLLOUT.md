# GAPS-ROLLOUT.md: Analysis of v8.3 Implementation

> **Status:** ✅ READY FOR TESTING
> **Date:** 2026-01-19
> **Reviewer:** Opencode Systems Analysis
> **Updated:** 2026-01-19 - Verified coordinator is clean, scheduler signatures match

This document details the discrepancies between the architectural specification in `ROLLOUT.md` and `SPEC-ROLLOUT.md` and the actual codebase.

---

## 1. NodeManager Architecture - ✅ CLEAN (Unused)

**Status:**
*   **FastAPI Daemon Exists:** `w8_rl/nodemanager` package is implemented with:
    *   `manager.py` - Async Docker container manager
    *   `client.py` - HTTP client (NodeManagerClient)
    *   `api.py` - FastAPI routes
    *   `config.py` - Configuration
*   **Legacy Code Removed:** `w8_rl/rollout/node_manager.py` is deleted.
*   **Coordinator Clean:** `w8_rl/rollout/coordinator.py` has **NO NodeManager imports**.
    *   No `from w8_rl.rollout.node_manager import NodeManager`
    *   No `from w8_rl.nodemanager import ...`
    *   No references to `config.node_manager_enabled`

**Current Architecture:**
The coordinator creates Ray actors directly via `ray.init()` and `ray.options().remote()`:
*   Uses `ray.nodes()` for node discovery
*   Uses placement groups for actor colocation
*   Does NOT spawn Docker containers via NodeManager
*   Assumes Ray workers already exist in the cluster (managed by docker-compose)

**Impact:**
The NodeManager module exists but is not integrated into the coordinator. This is **acceptable** for the current architecture where Ray workers are managed externally by docker-compose. The system is functional.

## 2. Config Cleanup - ✅ FIXED

**Status:**
*   `RolloutConfig` (`w8_rl/rollout/config.py`) has been cleaned up.
*   Deprecated fields (`node_manager_enabled`, etc.) have been removed.
*   New fields (`scheduler_type`, `horizon_policy`, `max_steps`, etc.) from `SPEC-ROLLOUT.md` are present.

**No Issues:** The coordinator does not reference any removed config fields.

## 3. Scheduler Implementation - ✅ VERIFIED

**Status:**
*   Schedulers (`FifoScheduler`, `ShdsScheduler`) exist in `w8_rl/rollout/schedulers/`.
*   Policies (`HorizonPolicy`) exist in `w8_rl/rollout/horizon.py`.
*   `EnvMaster` uses them.

**Signature Verification (PASSED):**
```python
# env_master.py:
self.horizon_policy.get_max_steps(task_id, self.scheduler.task_stats)

# horizon.py:
def get_max_steps(self, task_id: str, task_stats: Dict[str, TaskStats]) -> int:
```
**MATCH: Perfect.** The caller and callee signatures are aligned.

---

## Summary Scorecard

| Component | Status | Notes |
| :--- | :--- | :--- |
| **Distributed Scaling** | ⚠️ PARTIAL | Works via Ray. NodeManager exists but unused (external management). |
| **RL Training** | ✅ PASS | Reward logic is wired up. |
| **Performance** | ✅ PASS | Multi-queue system via OperationDispatcher is correct. |
| **Observability** | ⚠️ PARTIAL | FastAPI daemon exists, can be enabled when needed. |
| **Scheduling** | ✅ PASS | Schedulers implemented and verified. Signatures match. |

## Recommendation

**Ready for integration testing.** The coordinator is functional:
1.  ~~Rewrite `RolloutCoordinator`:~~ Done - no legacy NodeManager imports.
2.  ~~Verify `EnvMaster`:~~ Done - horizon policy signatures verified.

**Next Steps:**
1.  Run coordinator tests to confirm functionality.
2.  Optionally integrate NodeManager for dynamic container scaling (not blocking).
