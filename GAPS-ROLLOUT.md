# GAPS-ROLLOUT.md: Analysis of v8.3 Implementation

> **Status:** ❌ FAILED
> **Date:** 2026-01-14
> **Reviewer:** Opencode Systems Analysis

This document details the discrepancies between the architectural specification in `ROLLOUT.md` and the actual codebase found in `swe_rl/rollout/`.

---

## 1. NodeManager Architecture (Critical Breakdown) - ❌ FAIL

**Original Issue:**
The `NodeManager` Ray actor caused blocking I/O with `docker-py`. The agreed solution was to migrate to a **FastAPI Daemon** architecture (`swe_rl/nodemanager`).

**Current Status (Broken Integration):**
1.  **FastAPI Daemon Exists:** The package `swe_rl/nodemanager` has been implemented correctly (FastAPI, aiodocker).
2.  **Legacy Code Removed:** The file `swe_rl/rollout/node_manager.py` has been deleted from the host filesystem.
3.  **Coordinator Broken:** `RolloutCoordinator` (`swe_rl/rollout/coordinator.py`) **was NOT updated**. It still attempts to import and use the deleted `NodeManager` class:
    ```python
    # swe_rl/rollout/coordinator.py line 26
    from swe_rl.rollout.node_manager import NodeManager
    ```
    ```python
    # swe_rl/rollout/coordinator.py line 427
    manager = NodeManager.options(...).remote(...)
    ```

**Impact:**
The system is statically broken. It will fail with `ImportError` on the host. Inside the Docker container, tests paradoxically passed likely due to caching artifacts (stale `node_manager.py` remaining in the image from previous builds), but the codebase on the host is definitively inconsistent.

**Corrective Action Required:**
The `RolloutCoordinator` must be rewritten to:
1.  Remove the `NodeManager` Ray actor logic.
2.  Import and use `swe_rl.nodemanager.client.NodeManagerClient`.
3.  Replace `_create_node_managers` with a client connection check.

## 2. Config Inconsistency - ❌ FAIL

**Status:**
*   `RolloutConfig` (`swe_rl/rollout/config.py`) still contains deprecated fields:
    *   `node_manager_enabled`
    *   `node_manager_health_check_interval_s`
    *   `node_manager_log_tail_lines`
*   `RolloutCoordinator` uses these deprecated fields.

**Impact:**
This confirms that the refactoring was incomplete. Only the new files were added and the old file deleted; the consumers (`coordinator.py`, `config.py`) were not updated.

## 3. Operation-Specific Queues - ✅ FIXED

**Status:** Verified correct implementation in `env_actor.py` and `operation_queues.py`.

---

## Summary Scorecard

| Component | Status | Notes |
| :--- | :--- | :--- |
| **Distributed Scaling** | ❌ FAIL | Coordinator crashes on startup due to missing import and stale logic. |
| **RL Training** | ✅ PASS | Reward logic is wired up. |
| **Performance** | ✅ PASS | Multi-queue system via OperationDispatcher is correct. |
| **Observability** | ❌ FAIL | New FastAPI daemon exists but is not used. Config is stale. |
| **Reboot Optimization**| ✅ PASS | Userspace reboot logic added. |

## Recommendation

**Do not merge.** The integration is incomplete.
1.  Update `swe_rl/rollout/coordinator.py` to use `NodeManagerClient`.
2.  Clean up `swe_rl/rollout/config.py` (remove deprecated fields) OR update `coordinator.py` to stop using them.
