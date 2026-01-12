# GAPS-ROLLOUT.md: Analysis of v8.2 Implementation Deviations

> **Status:** ⚠️ PARTIAL SUCCESS
> **Date:** 2026-01-12
> **Reviewer:** Opencode Systems Analysis

This document details the discrepancies between the architectural specification in `ROLLOUT.md` and the actual codebase found in `swe_rl/rollout/`.

---

## 1. Missing Operation-Specific Queues (Critical Performance Issue)

**The Promise (`ROLLOUT.md`):**
"Mandatory queue separation inside EnvWorker" to prevent GPU starvation. Specifically requires four distinct queues:
1.  `navigate_queue` (Low priority)
2.  `screenshot_queue` (High priority)
3.  `execute_queue` (Medium priority)
4.  `eval_queue` (Low priority)

**The Code (`swe_rl/rollout/env_actor.py`):**
*   **Single FIFO Queue:** The implementation uses a single generic queue for all actions.
    ```python
    # env_actor.py line 171
    self.action_queue: asyncio.Queue = asyncio.Queue()
    ```
*   **Starvation Risk:** A long navigation action (e.g., waiting 5s for page load) will block subsequent screenshot actions in the queue, potentially starving the GPU-based InferenceRouter which needs a steady stream of screenshots. This defeats the "pipelining" goal of the architecture.

## 2. Infrastructure Blindness in Ray Dashboard (Observability Gap)

**The Issue:**
The Ray Dashboard (port 8265) provides visibility into Python actors but is completely blind to the critical underlying infrastructure: the `android-world` emulator and task containers.

*   **No Visibility:** If an emulator hangs or crashes silently, Ray reports the `EnvActor` as "healthy" (idle) while the system is stalled.
*   **No Logs:** Emulator logs are trapped in the Docker container and not visible in the Dashboard's log viewer.
*   **No Control:** There is no mechanism to restart a specific node's emulator via the Ray control plane.

**Recommendation (The "NodeManager" Pattern):**
Implement a `NodeManager` Ray Actor (one per node) to act as a bridge:
*   **Health Checks:** Periodically ping the local `adb` and `docker` daemons.
*   **Log Proxy:** Stream container logs to the actor's stdout so they appear in the Dashboard.
*   **Lifecycle:** Expose `restart_emulator()` methods callable from the coordinator.

---

## Improvements (Fixed Items)

*   **Distributed Architecture:** `EnvActor`, `EnvMaster`, and `InferenceRouter` are now properly implemented as `@ray.remote` actors. `RolloutCoordinator` correctly uses placement groups to enforce locality.
*   **RL Rewards:** Reward signals are correctly collected and computed using `swe_rl.rewards.chromiumrl`.
*   **Userspace Reboot:** Optimization is implemented.
*   **Configuration:** `adb_host` added to config.

---

## Summary Scorecard

| Component | Status | Issue |
| :--- | :--- | :--- |
| **Distributed Scaling** | ✅ PASS | Ray actors and placement groups implemented. |
| **RL Training** | ✅ PASS | Reward logic is wired up. |
| **Performance** | ❌ FAIL | Single queue bottleneck persists. |
| **Observability** | ❌ FAIL | Ray Dashboard cannot see/manage emulators. |
| **Reboot Optimization**| ✅ PASS | Userspace reboot logic added. |

## Recommendation

**Merge with caution.** The system is functional but fragile. The lack of multi-queues will hurt throughput, and the lack of infrastructure visibility will make debugging distributed failures ("zombie emulators") extremely difficult. These two gaps must be prioritized for the v8.3 release.
