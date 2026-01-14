# GAPS-ROLLOUT.md: Analysis of v8.3 Implementation

> **Status:** ✅ READY FOR TESTING
> **Date:** 2026-01-14
> **Reviewer:** Opencode Systems Analysis

This document details the discrepancies between the architectural specification in `ROLLOUT.md` and the actual codebase found in `swe_rl/rollout/`.

---

## 1. NodeManager Blocking I/O - ✅ FIXED

**Original Issue:**
The `NodeManager` actor was implemented as an async Ray actor using the synchronous blocking `docker` client, causing event loop starvation.

**Resolution:**
Migrated to a standalone **FastAPI Daemon** architecture with proper async I/O:

| Component | Implementation |
|-----------|----------------|
| API | FastAPI (`swe_rl/nodemanager/api.py`) |
| Server | uvicorn |
| Docker client | **aiodocker** (fully async) |
| Concurrency | asyncio.TaskGroup, asyncio.Semaphore |
| State | In-memory + periodic snapshot |

**Verification:**
*   Legacy `swe_rl/rollout/node_manager.py` deleted.
*   Coordinator updated to use `swe_rl.nodemanager.client`.
*   Tests `tests/rollout/test_cleanup_verification.py` passed in clean Docker environment.

## 2. Operation-Specific Queues - ✅ FIXED

**The Implementation:**
`EnvActor` correctly uses `OperationDispatcher` to route CDP operations (`navigate`, `screenshot`, `execute`, `eval`) through separate queues. This prevents long-running navigation commands from blocking high-priority screenshot captures.

*   **Status:** Verified correct implementation in `env_actor.py` and `operation_queues.py`.

## 3. Reward System - ✅ VERIFIED WORKING

**All 5 rewards tested and operational:**

| Reward | Status | Notes |
|--------|--------|-------|
| Visual (SSIM) | ✅ | Correctly skips when `visual_test_url` is None |
| Semantic | ✅ | Accessibility tree comparison |
| ChromiumRL | ✅ | WootzApp signals from Android emulator |
| Patch Similarity | ✅ | Diff comparison with gold patch |
| Test (FAIL_TO_PASS) | ✅ | SWE-bench test harness |

---

## Summary Scorecard

| Component | Status | Notes |
|-----------|--------|-------|
| **Distributed Scaling** | ✅ PASS | Ray actors and placement groups implemented |
| **RL Training** | ✅ PASS | All 5 rewards wired up and verified |
| **Performance** | ✅ PASS | Multi-queue system via OperationDispatcher |
| **Observability** | ✅ PASS | FastAPI daemon with aiodocker |
| **Reboot Optimization** | ✅ PASS | Userspace reboot logic + health polling |

## Recommendation

**Merge and Deploy.** The codebase has been verified in a clean Docker environment. The critical blocking I/O bug is resolved by the architecture shift to the FastAPI daemon.
