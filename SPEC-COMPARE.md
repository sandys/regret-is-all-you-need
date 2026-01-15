# SPEC-COMPARE.md - Reward Comparison Proofs (Design2Code + SWE-bench-verified)

This specification defines two non-training proofs that SWE-RL rewards provide better sample efficiency and denser gradients than baseline metrics. It covers both Design2Code and SWE-bench-verified frontend tasks. Common logic is abstracted and each suite has its own section.

All executions MUST occur in Docker. No host execution is allowed.

---

## Common Scope and Definitions

- Suite A: Design2Code
- Suite B: SWE-bench-verified (frontend tasks only)

Official metrics:
- Design2Code: `design2code_official.final_score`
- SWE-bench-verified: FAIL_TO_PASS test pass rate and `is_resolved`

SWE-RL rewards:
- Use `RewardBundle` outputs in `rewards.json`
- A derived `analysis_reward` may be computed for density tests if a component is flat

---

## Common Blocking Requirements

These must be satisfied before running any analysis. If not, the run must fail (non-zero exit) and explain why.

1) Official metric must be present for all included attempts
- Design2Code: `design2code_official.final_score` is required
- SWE-bench-verified: `test_result.fail_to_pass_passed` and `fail_to_pass_total` are required

2) No placeholder or neutral reward values
- Any hard-coded reward (e.g., fixed 1.0 for semantic) invalidates the proof
- Any silent fallback to neutral values (0.5) invalidates the proof

3) Deterministic environment is mandatory
- Fixed viewport, fixed fonts, no animations
- Same container image and deterministic test commands
- If the deterministic preflight fails, analysis must fail

---

## Common Output Layout

All analysis outputs are written under `output/analysis/`:

```
output/analysis/
├── design2code/
│   ├── sample_efficiency.json
│   ├── sample_efficiency.csv
│   └── perturbations/
│       ├── summary.json
│       └── summary.csv
├── swe_bench_verified/
│   ├── sample_efficiency.json
│   ├── sample_efficiency.csv
│   └── perturbations/
│       ├── summary.json
│       └── summary.csv
└── combined_report.json
```

---

## Common Analysis Runner (Single Entry Point)

### Script
`scripts/run_reward_comparison.sh`

### Behavior
1) Build full stack (mandatory)
2) Run `swe-rl evaluate` for the selected suite
3) Run sample-efficiency analysis
4) Run density/gradient analysis
5) Emit combined report

### Example
```
./scripts/run_reward_comparison.sh \
  --suite design2code \
  --limit 50 \
  --best-of-k 16 \
  --target-score 0.70 \
  --output output/analysis

./scripts/run_reward_comparison.sh \
  --suite swe-bench-verified \
  --limit 50 \
  --best-of-k 16 \
  --target-score 0.80 \
  --output output/analysis
```

---

## Suite A: Design2Code

### Official Metric
- `design2code_official.final_score`

### Test A1: Sample-Efficiency Proxy (Best-of-K)

Use the selection curve over K attempts to show fewer samples are needed to reach a target official score.

Inputs:
- `output/instances/{instance_id}/attempt_{k}/rewards.json`

Required fields per attempt:
- `combined_reward`
- `rewards.visual`
- `rewards.chromiumrl.total`
- `rewards.ground_truth.combined`
- `design2code_official.final_score`

New module:
- `swe_rl/analysis/sample_efficiency.py`

CLI:
```
python -m swe_rl.analysis.sample_efficiency \
  --input output \
  --suite design2code \
  --max-k 16 \
  --target-score 0.70 \
  --signals combined,ground_truth,visual,chromiumrl,random,oracle \
  --random-trials 100 \
  --seed 123 \
  --output output/analysis/design2code/sample_efficiency.json
```

Signals:
- combined, ground_truth, visual, chromiumrl, random, oracle

Output metrics:
- success_rate[K]
- median_score[K]
- K@50, K@80
- AUC for success_rate vs K

Acceptance criteria:
- `combined` must reach target at lower K than `visual` and `random`

### Test A2: Reward Density / Gradient (HTML Perturbations)

Generate deterministic HTML perturbations and compare reward monotonicity and near-miss separation.

New modules:
- `swe_rl/analysis/perturb_design2code.py`
- `swe_rl/analysis/perturbations.py`

CLI:
```
python -m swe_rl.analysis.perturb_design2code \
  --tasks design2code_0000 design2code_0001 \
  --variants small:3 medium:3 large:2 \
  --run-official \
  --output output/analysis/design2code/perturbations \
  --max-per-task 8
```

Perturbations (deterministic CSS injection):
- small: 2px padding, +1px font, minor background, translate(1px,1px)
- medium: 10px padding, +4px font + letter spacing, opacity 0.9
- large: scale 0.9, blur 1px

Analysis reward:
```
analysis_reward = 0.50 * ground_truth.combined + 0.25 * visual + 0.25 * chromiumrl.total
```
- Drop any component with variance < 0.01 across variants and renormalize.

Metrics:
- Spearman correlation between severity and reward
- Near-miss separation (delta between severity 0 and 1)
- Gradient strength (mean delta per severity step)

Acceptance criteria:
- analysis_reward shows stronger monotonicity than official score
- analysis_reward shows larger near-miss separation than official score

---

## Suite B: SWE-bench-verified (Frontend Tasks)

### Official Metric
- FAIL_TO_PASS test pass rate and `is_resolved`
- These are deterministic in SWE-bench-verified containers

### Determinism Contract for Frontend Signals
Frontend CDP/visual metrics are inherently noisy. To use them as rewards:

Mandatory controls:
- Fixed viewport and DPR
- Disable animations and transitions via injected CSS
- Disable smooth scrolling
- Freeze time (if possible) or avoid time-dependent UI
- Use consistent fonts (ship fonts in image)
- Use deterministic asset sources (no random CDN)

If any control fails, CDP/visual signals are allowed only as auxiliary metrics, not as official targets.

### Test B1: Sample-Efficiency Proxy (Best-of-K)

Use test pass rate as the official metric. Show SWE-RL reward selects patches with higher pass rate using fewer samples.

Inputs:
- `output/instances/{instance_id}/attempt_{k}/rewards.json`

Required fields per attempt:
- `test.is_resolved`
- `test.pass_rate`
- `combined_reward`

CLI:
```
python -m swe_rl.analysis.sample_efficiency \
  --input output \
  --suite swe-bench-verified \
  --max-k 16 \
  --target-score 0.80 \
  --signals combined,patch_similarity,visual,chromiumrl,random,oracle \
  --random-trials 100 \
  --seed 123 \
  --output output/analysis/swe_bench_verified/sample_efficiency.json
```

Signals:
- combined, patch_similarity, visual, chromiumrl, random
- oracle = select max test pass rate

Official metric for this suite:
- `test.pass_rate` or `is_resolved` (binary)

Acceptance criteria:
- `combined` reaches target at lower K than `patch_similarity` and `random`

### Test B2: Reward Density / Gradient (Patch Perturbations)

No official visual target exists in SWE-bench-verified. Use patch perturbations to create near-miss steps.

Protocol:
- Start from a known good patch (gold or best-of-K best)
- Generate perturbations by dropping or reversing a small subset of hunks
- Severity = number of reverted hunks

Example perturbations:
- severity 0: full patch
- severity 1: drop 1 hunk
- severity 2: drop 2 hunks
- severity 3: drop 3 hunks

For each perturbation:
- Apply patch
- Run tests
- Collect CDP signals
- Save rewards.json and metadata

Metrics:
- Monotonicity: severity vs `combined_reward` and `chromiumrl.total`
- Near-miss separation: delta between severity 0 and 1
- Gradient strength: delta per severity step

Acceptance criteria:
- `combined_reward` and `chromiumrl.total` show monotonic decline with severity
- `combined_reward` has higher variance than test pass rate across perturbations

---

## ChromiumRL Extensions for SWE-bench-verified (Suggestions)

These signals can be implemented in Chromium to create deterministic, frontend-specific rewards:

1) DOM structural diff
- Serialize DOM tree with stable ordering
- Compute tree edit distance vs reference snapshot
- Output normalized diff score [0,1]

2) Layout box diff
- Snapshot element bounding boxes for key nodes
- Compare against reference boxes (L1 distance normalized)

3) Computed style diff
- Capture computed styles for key nodes
- Compare against reference styles (exact match rate)

4) Accessibility tree diff
- Compute A11y tree distance vs reference

5) Render stability
- Count layout/paint events after idle (no further changes over X ms)
- Penalize unstable pages

6) Text content diff
- Extract text nodes, compare with reference (sequence similarity)

These signals are suitable for deterministic evaluation when reference snapshots are available. They can be added as optional metrics in `RewardBundle` and included in `combined_reward` for SWE-bench-verified frontend tasks.

### ChromiumRL CDP Schema (Granular, Proposed)

This schema can be used for both Design2Code and SWE-bench-verified frontend tasks.

Design2Code usage:
- If reference HTML is available, capture a full reference snapshot and compute DOM/layout/style/a11y diffs.
- If only a reference image is available, compute image/text diffs and omit DOM/layout/style/a11y. Missing components must be explicit and excluded from `overallScore`.

Domain: `ChromiumRL` (custom CDP domain)

#### Types
```
ViewportSpec {
  width: integer,
  height: integer,
  deviceScaleFactor: number,
  isMobile: boolean
}

DeterminismStatus {
  viewportLocked: boolean,
  animationsDisabled: boolean,
  fontsLocked: boolean,
  assetsFrozen: boolean,
  timeFrozen: boolean,
  status: "ok" | "partial" | "fail"
}

SnapshotMetadata {
  version: string,
  createdAtMs: number,
  viewport: ViewportSpec,
  url: string,
  domHash: string,
  imageHash: string
}

ImageDiffMetrics {
  ssim: number,
  msSsim: number,
  psnr: number,
  butteraugli: number,
  edgeIoU: number,
  colorHist: number,
  textMaskIoU: number,
  score: number
}

DomDiffMetrics {
  nodeInsertions: integer,
  nodeDeletions: integer,
  attributeChanges: integer,
  textChanges: integer,
  subtreeMoves: integer,
  structuralDistance: number,
  score: number
}

LayoutDiffMetrics {
  comparedNodes: integer,
  meanAbsDeltaPx: number,
  p95AbsDeltaPx: number,
  maxAbsDeltaPx: number,
  outlierCount: integer,
  score: number
}

StyleDiffMetrics {
  comparedNodes: integer,
  propertyChanges: integer,
  meanDelta: number,
  topChangedProperties: [string],
  score: number
}

LayerDiffMetrics {
  comparedLayers: integer,
  meanBoundsDeltaPx: number,
  meanOpacityDelta: number,
  meanTransformDelta: number,
  score: number
}

A11yDiffMetrics {
  roleChanges: integer,
  nameChanges: integer,
  stateChanges: integer,
  treeDistance: number,
  score: number
}

TextDiffMetrics {
  levenshteinDistance: integer,
  normalizedDistance: number,
  wordErrorRate: number,
  score: number
}

InteractionDiffMetrics {
  comparedTargets: integer,
  hitTestMismatches: integer,
  focusOrderDistance: number,
  score: number
}

RenderStabilityMetrics {
  layoutCountAfterIdle: integer,
  paintCountAfterIdle: integer,
  stableWindowMs: integer,
  score: number
}

ReferenceSnapshot {
  id: string,
  meta: SnapshotMetadata,
  determinism: DeterminismStatus
}

DiffResult {
  referenceId: string,
  meta: SnapshotMetadata,
  determinism: DeterminismStatus,
  image: ImageDiffMetrics,
  dom: DomDiffMetrics,
  layout: LayoutDiffMetrics,
  style: StyleDiffMetrics,
  layer: LayerDiffMetrics,
  a11y: A11yDiffMetrics,
  text: TextDiffMetrics,
  interaction: InteractionDiffMetrics,
  stability: RenderStabilityMetrics,
  overallScore: number,
  scoreWeights: { [string]: number }
}
```

#### Commands
```
ChromiumRL.captureReferenceSnapshot(ReferenceSnapshotParams) -> ReferenceSnapshot
ChromiumRL.computeDiff(ComputeDiffParams) -> DiffResult
ChromiumRL.getSignals(GetSignalsParams) -> DiffResult
```

#### Parameters
```
ReferenceSnapshotParams {
  tag: string,
  viewport: ViewportSpec,
  includeImage: boolean,
  includeDom: boolean,
  includeLayout: boolean,
  includeStyle: boolean,
  includeLayer: boolean,
  includeA11y: boolean,
  includeText: boolean,
  includeInteraction: boolean,
  includeStability: boolean
}

ComputeDiffParams {
  referenceId: string,
  viewport: ViewportSpec,
  includeImage: boolean,
  includeDom: boolean,
  includeLayout: boolean,
  includeStyle: boolean,
  includeLayer: boolean,
  includeA11y: boolean,
  includeText: boolean,
  includeInteraction: boolean,
  includeStability: boolean
}

GetSignalsParams {
  referenceId: string,
  viewport: ViewportSpec
}
```

#### Events
```
ChromiumRL.referenceCaptured { reference: ReferenceSnapshot }
ChromiumRL.diffComputed { result: DiffResult }
```

#### Scoring Guidance
- Each `score` must be normalized to [0,1], 1.0 means identical to reference.
- `overallScore` is a weighted combination of available scores.
- Missing components must be explicit (no neutral default) and excluded from weights.
- If `determinism.status != "ok"`, the run must be marked invalid for official comparison.

#### Example CDP Response
```
{
  "result": {
    "referenceId": "ref-123",
    "meta": {
      "version": "chromiumrl-0.2",
      "createdAtMs": 1737000000000,
      "viewport": {"width": 1280, "height": 720, "deviceScaleFactor": 1, "isMobile": false},
      "url": "http://localhost:8000/",
      "domHash": "6c3e9f...",
      "imageHash": "c0a9aa..."
    },
    "determinism": {
      "viewportLocked": true,
      "animationsDisabled": true,
      "fontsLocked": true,
      "assetsFrozen": true,
      "timeFrozen": true,
      "status": "ok"
    },
    "image": {"ssim": 0.96, "msSsim": 0.94, "psnr": 28.4, "butteraugli": 0.12, "edgeIoU": 0.91, "colorHist": 0.97, "textMaskIoU": 0.88, "score": 0.93},
    "dom": {"nodeInsertions": 2, "nodeDeletions": 0, "attributeChanges": 5, "textChanges": 1, "subtreeMoves": 1, "structuralDistance": 0.08, "score": 0.92},
    "layout": {"comparedNodes": 120, "meanAbsDeltaPx": 1.8, "p95AbsDeltaPx": 6.2, "maxAbsDeltaPx": 12.0, "outlierCount": 3, "score": 0.90},
    "style": {"comparedNodes": 120, "propertyChanges": 12, "meanDelta": 0.04, "topChangedProperties": ["color", "font-size"], "score": 0.88},
    "layer": {"comparedLayers": 18, "meanBoundsDeltaPx": 2.1, "meanOpacityDelta": 0.01, "meanTransformDelta": 0.02, "score": 0.91},
    "a11y": {"roleChanges": 0, "nameChanges": 2, "stateChanges": 1, "treeDistance": 0.05, "score": 0.95},
    "text": {"levenshteinDistance": 4, "normalizedDistance": 0.02, "wordErrorRate": 0.03, "score": 0.98},
    "interaction": {"comparedTargets": 24, "hitTestMismatches": 1, "focusOrderDistance": 0.04, "score": 0.96},
    "stability": {"layoutCountAfterIdle": 0, "paintCountAfterIdle": 0, "stableWindowMs": 2000, "score": 1.0},
    "overallScore": 0.93,
    "scoreWeights": {"image": 0.35, "dom": 0.15, "layout": 0.15, "style": 0.10, "a11y": 0.10, "text": 0.10, "interaction": 0.05}
  }
}
```

---

## Explicit Pass/Fail Thresholds

These thresholds make the proof automatic. If a run does not meet these thresholds, mark the suite as failed in `combined_report.json`.

### Design2Code thresholds
- Sample efficiency:
  - `combined` K@50 <= 8
  - `combined` K@50 < `visual` K@50 and < `random` K@50
  - `combined` AUC >= 0.40
- Density:
  - analysis_reward monotonicity (median Spearman) >= 0.60
  - analysis_reward near-miss delta (median severity0->1) >= 0.08
  - analysis_reward gradient strength (median) >= 0.06

### SWE-bench-verified thresholds
- Sample efficiency:
  - `combined` K@50 <= 10
  - `combined` K@50 < `patch_similarity` K@50 and < `random` K@50
  - `combined` AUC >= 0.35
- Density:
  - combined_reward monotonicity (median Spearman) >= 0.55
  - combined_reward near-miss delta (median severity0->1) >= 0.06
  - combined_reward gradient strength (median) >= 0.05

---

## combined_report.json schema (informal)

```json
{
  "meta": {
    "generated_at": "2026-01-15T12:34:56Z",
    "suites": ["design2code", "swe_bench_verified"],
    "input_dir": "output",
    "output_dir": "output/analysis"
  },
  "design2code": {
    "sample_efficiency": {
      "signals": {
        "combined": {
          "success_rate": {"1": 0.12, "2": 0.18, "4": 0.30, "8": 0.52, "16": 0.70},
          "median_score": {"1": 0.41, "2": 0.48, "4": 0.56, "8": 0.66, "16": 0.73},
          "k_at_50": 8,
          "k_at_80": 16,
          "auc_success": 0.46
        },
        "random": {
          "success_rate": {"1": 0.05, "2": 0.08, "4": 0.13, "8": 0.21, "16": 0.33},
          "median_score": {"1": 0.32, "2": 0.37, "4": 0.42, "8": 0.48, "16": 0.54},
          "k_at_50": null,
          "k_at_80": null,
          "auc_success": 0.23
        }
      }
    },
    "density": {
      "analysis_reward": {
        "monotonicity_spearman_median": 0.72,
        "monotonicity_spearman_ci95": [0.61, 0.80],
        "near_miss_delta_median": 0.12,
        "near_miss_delta_ci95": [0.08, 0.16],
        "gradient_strength_median": 0.09
      },
      "official_final_score": {
        "monotonicity_spearman_median": 0.54,
        "monotonicity_spearman_ci95": [0.42, 0.64],
        "near_miss_delta_median": 0.06,
        "near_miss_delta_ci95": [0.03, 0.09],
        "gradient_strength_median": 0.04
      }
    },
    "verdicts": {
      "sample_efficiency_pass": true,
      "density_pass": true
    }
  },
  "swe_bench_verified": {
    "sample_efficiency": {
      "signals": {
        "combined": {
          "success_rate": {"1": 0.10, "2": 0.16, "4": 0.28, "8": 0.44, "16": 0.62},
          "median_score": {"1": 0.58, "2": 0.64, "4": 0.72, "8": 0.80, "16": 0.86},
          "k_at_50": 8,
          "k_at_80": 16,
          "auc_success": 0.41
        },
        "random": {
          "success_rate": {"1": 0.04, "2": 0.07, "4": 0.12, "8": 0.20, "16": 0.30},
          "median_score": {"1": 0.46, "2": 0.51, "4": 0.57, "8": 0.63, "16": 0.69},
          "k_at_50": null,
          "k_at_80": null,
          "auc_success": 0.21
        }
      }
    },
    "density": {
      "combined_reward": {
        "monotonicity_spearman_median": 0.66,
        "monotonicity_spearman_ci95": [0.52, 0.76],
        "near_miss_delta_median": 0.10,
        "near_miss_delta_ci95": [0.06, 0.14],
        "gradient_strength_median": 0.08
      },
      "test_pass_rate": {
        "monotonicity_spearman_median": 0.50,
        "monotonicity_spearman_ci95": [0.36, 0.62],
        "near_miss_delta_median": 0.04,
        "near_miss_delta_ci95": [0.02, 0.07],
        "gradient_strength_median": 0.03
      }
    },
    "verdicts": {
      "sample_efficiency_pass": true,
      "density_pass": true
    }
  }
}
```

---

## Unit Test Strategy

All tests run in Docker under `tests/analysis/`.

### sample_efficiency tests
- Validate loader and ordering
- Validate selection logic per signal
- Validate success_rate, median_score, K@50/K@80
- Validate random baseline determinism

### perturbations tests
- CSS injection placement
- Deterministic output hash for same input
- Unique hash per variant
- Severity metadata correctness

### density metrics tests
- Spearman correlation on synthetic inputs
- Variance drop and weight renormalization

Execution:
```
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
  pytest tests/analysis -v
```
