# GAPS and Critical Issues Status

## Resolved Critical Issues

The following critical issues identified in previous reviews have been **RESOLVED**:

1.  **[FIXED] Invalid "Gold" Container (Fake Rewards)**
    *   **Resolution:** `swe_rl/openhands/reward_collector.py` now correctly applies the `gold_patch` to the gold container using `git apply`. This ensures the Visual, Semantic, and ChromiumRL rewards are calculated against the true fixed state, not the buggy state.

2.  **[FIXED] Fake Fallback Agent**
    *   **Resolution:** The deceptive `_solve_fallback` method has been removed from `swe_rl/openhands/agent.py`. The agent now properly fails with a clear error if OpenHands dependencies are missing, preventing "silent failure" scenarios.

3.  **[FIXED] Ambiguous Browser Verification**
    *   **Resolution:** `scripts/run_all_tasks.sh` now explicitly parses the `/json/version` response from the Android emulator and verifies that the browser is `Chrome/127.x` (WootzApp), preventing silent fallback to standard Chrome.

4.  **[FIXED] Incomplete Gemini Verification**
    *   **Resolution:** `scripts/run_all_tasks.sh` now instantiates the `OpenHandsAgent` during the pre-flight check. This rigorously validates that the Gemini credentials are valid and the model configuration is correct before any heavy tasks begin.

## Current Status

The codebase currently complies with the project's critical requirements:
*   **Multi-Signal Rewards:** Correctly implemented with valid gold standard comparison.
*   **Gemini Only:** Enforced at both pre-flight and runtime.
*   **WootzApp Requirement:** Enforced via strict version checking.
*   **Emulator Restart:** Enforced in the main execution loop.

## ChromiumRL Benchmark Gaps (2026-01-09)

Based on the ChromiumRL vs Official Design2Code comparison, the following gaps need to be addressed:

### P0: Critical for Model Labs Demo

1. **[GAP] CLIP Score is Placeholder (0.5)**
   * **Impact:** Cannot compare to official CLIP scores
   * **Location:** `swe_rl/rewards/ground_truth.py`
   * **Fix:** Implement real CLIP similarity using `open-clip-torch`

2. **[GAP] 3/4 ChromiumRL Signals Saturated at 1.0**
   * **Impact:** No RL gradient for layout_timing, cls_attribution, touch_fidelity
   * **Location:** `swe_rl/rewards/chromium_rl.py`
   * **Fix:** Either find harder test cases OR add finer-grained signals

### P1: Important for Validation

3. **[GAP] SSIM ~7% Lower Than Official**
   * **Impact:** Metrics not directly comparable
   * **Cause:** Different viewport/screenshot settings
   * **Fix:** Match official Design2Code viewport (1280x720 or similar)

4. **[GAP] Only 5 Samples Tested**
   * **Impact:** Not statistically significant
   * **Fix:** Run full 484-sample Design2Code benchmark

### P2: Nice to Have

5. **[GAP] Full Design2Code Metrics Unavailable**
   * **Impact:** Cannot compare block_match, text, position, color
   * **Cause:** These require reference HTML (not just image)
   * **Fix:** Extract reference HTML from Design2Code dataset

### Proposed New ChromiumRL Signals

To add more discriminative power:

| Signal | CDP Source | Expected Variance |
|--------|------------|-------------------|
| `paint_time` | Performance.metrics | High |
| `dom_depth` | DOM.getDocument | Medium |
| `style_recalc` | Performance.metrics | High |
| `layer_count` | LayerTree.compositingReasons | Medium |
| `scroll_perf` | Input.dispatchScrollEvent | High |

See `CHROMIUMRL_BENCHMARK_REPORT.md` for full analysis.

---

## Remaining Minor Notes

*   **Type Hinting:** `swe_rl/rewards/semantic_reward.py` has minor type hint mismatches (e.g. `List[Dict]` vs `Optional`) that are handled correctly at runtime but may flag static analysis tools.
*   **Dependency Management:** Ensure `openhands` dependencies are correctly installed in the container, as they are dynamic imports in `agent.py`.

**Critical gaps for model labs demo: P0 items above.**
