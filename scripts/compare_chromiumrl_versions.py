#!/usr/bin/env python3
"""
Compare ChromiumRL versions against baseline.

Usage:
    python scripts/compare_chromiumrl_versions.py --baseline v1 --current-dir output/
    python scripts/compare_chromiumrl_versions.py --baseline v1 --current-file baselines/chromiumrl_v2.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import statistics


@dataclass
class MetricStats:
    mean: float
    std: float
    min: float
    max: float

    def to_dict(self) -> Dict[str, float]:
        return {"mean": self.mean, "std": self.std, "min": self.min, "max": self.max}


def load_baseline(version: str) -> Dict[str, Any]:
    """Load baseline from baselines/ directory."""
    baseline_path = Path(__file__).parent.parent / "baselines" / f"chromiumrl_{version}_baseline.json"
    if not baseline_path.exists():
        print(f"ERROR: Baseline {version} not found at {baseline_path}")
        sys.exit(1)
    with open(baseline_path) as f:
        return json.load(f)


def load_current_from_output(output_dir: Path) -> Dict[str, Any]:
    """Load current metrics from output directory."""
    instances = []

    # Find all Design2Code results
    instances_dir = output_dir / "instances"
    if not instances_dir.exists():
        print(f"ERROR: No instances directory found at {instances_dir}")
        sys.exit(1)

    for instance_dir in sorted(instances_dir.iterdir()):
        if not instance_dir.name.startswith("design2code_"):
            continue

        # Find latest attempt
        rewards_file = instance_dir / "attempt_1" / "rewards.json"
        if not rewards_file.exists():
            continue

        with open(rewards_file) as f:
            data = json.load(f)

        rewards = data.get("rewards", {})
        chromiumrl = rewards.get("chromiumrl", {})
        official = data.get("design2code_official", {})

        instances.append({
            "id": data["instance_id"],
            "our_metrics": {
                "ssim": rewards.get("visual", 0),
                "chromiumrl_total": chromiumrl.get("total", 0),
                # Original signals
                "compositor": chromiumrl.get("compositor", 0),
                "layout_timing": chromiumrl.get("layout_timing", 0),
                "cls_attribution": chromiumrl.get("cls_attribution", 0),
                "touch_fidelity": chromiumrl.get("touch_fidelity", 0),
                # NEW granular signals (2026-01-09)
                "paint_time": chromiumrl.get("paint_time", 0),
                "style_recalc": chromiumrl.get("style_recalc", 0),
                "layer_count": chromiumrl.get("layer_count", 0),
                "gpu_memory": chromiumrl.get("gpu_memory", 0),
                "lcp": chromiumrl.get("lcp", 0),
                # Raw values
                "raw_paint_time_ms": chromiumrl.get("raw_paint_time_ms", 0),
                "raw_style_recalc_ms": chromiumrl.get("raw_style_recalc_ms", 0),
                "raw_layer_count": chromiumrl.get("raw_layer_count", 0),
                "raw_gpu_memory_kb": chromiumrl.get("raw_gpu_memory_kb", 0),
                "raw_lcp_ms": chromiumrl.get("raw_lcp_ms", 0),
                # Other
                "semantic": rewards.get("semantic", {}).get("total", 0),
                "combined": data.get("combined_reward", 0),
            },
            "official_metrics": {
                "ssim": official.get("ssim", 0) if official else 0,
                "clip": official.get("clip", 0) if official else 0,
                "pixel_similarity": official.get("pixel_similarity", 0) if official else 0,
                "color_histogram": official.get("color_histogram", 0) if official else 0,
            }
        })

    if not instances:
        print("ERROR: No Design2Code instances found")
        sys.exit(1)

    return compute_aggregate_metrics(instances)


def compute_aggregate_metrics(instances: List[Dict]) -> Dict[str, Any]:
    """Compute aggregate metrics from per-instance data."""
    def stats(values: List[float]) -> Dict[str, float]:
        if not values:
            return {"mean": 0, "std": 0, "min": 0, "max": 0}
        return {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0,
            "min": min(values),
            "max": max(values),
        }

    # Original signals
    chromiumrl_total = [i["our_metrics"]["chromiumrl_total"] for i in instances]
    compositor = [i["our_metrics"]["compositor"] for i in instances]
    layout_timing = [i["our_metrics"]["layout_timing"] for i in instances]
    cls_attribution = [i["our_metrics"]["cls_attribution"] for i in instances]
    touch_fidelity = [i["our_metrics"]["touch_fidelity"] for i in instances]

    # NEW granular signals
    paint_time = [i["our_metrics"].get("paint_time", 0) for i in instances]
    style_recalc = [i["our_metrics"].get("style_recalc", 0) for i in instances]
    layer_count = [i["our_metrics"].get("layer_count", 0) for i in instances]
    gpu_memory = [i["our_metrics"].get("gpu_memory", 0) for i in instances]
    lcp = [i["our_metrics"].get("lcp", 0) for i in instances]

    ssim = [i["our_metrics"]["ssim"] for i in instances]
    semantic = [i["our_metrics"]["semantic"] for i in instances]
    combined = [i["our_metrics"]["combined"] for i in instances]

    official_ssim = [i["official_metrics"]["ssim"] for i in instances if i["official_metrics"]["ssim"]]
    official_clip = [i["official_metrics"]["clip"] for i in instances if i["official_metrics"]["clip"]]

    return {
        "samples": len(instances),
        "metrics": {
            "chromiumrl": {
                "total": stats(chromiumrl_total),
                # Original signals
                "compositor": stats(compositor),
                "layout_timing": stats(layout_timing),
                "cls_attribution": stats(cls_attribution),
                "touch_fidelity": stats(touch_fidelity),
                # NEW granular signals
                "paint_time": stats(paint_time),
                "style_recalc": stats(style_recalc),
                "layer_count": stats(layer_count),
                "gpu_memory": stats(gpu_memory),
                "lcp": stats(lcp),
            },
            "visual": {
                "ssim": stats(ssim),
            },
            "semantic": {
                "total": stats(semantic),
            },
            "combined_reward": stats(combined),
        },
        "official_d2c": {
            "ssim": stats(official_ssim),
            "clip": stats(official_clip),
        },
        "per_instance": instances,
    }


def compare_metrics(baseline: Dict, current: Dict) -> None:
    """Compare and print metrics comparison."""

    print("\n" + "=" * 80)
    print("CHROMIUMRL VERSION COMPARISON")
    print("=" * 80)
    print(f"\nBaseline samples: {baseline['samples']}")
    print(f"Current samples:  {current['samples']}")

    # ChromiumRL signals comparison
    print("\n" + "-" * 40)
    print("CHROMIUMRL SIGNALS")
    print("-" * 40)
    print(f"{'Signal':<20} {'Baseline':>10} {'Current':>10} {'Delta':>10} {'Status':>10}")
    print("-" * 60)

    # Original + new granular signals
    signals = [
        "total", "compositor", "layout_timing", "cls_attribution", "touch_fidelity",
        "paint_time", "style_recalc", "layer_count", "gpu_memory", "lcp",
    ]
    for signal in signals:
        b_data = baseline["metrics"]["chromiumrl"].get(signal, {"mean": 0, "std": 0})
        c_data = current["metrics"]["chromiumrl"].get(signal, {"mean": 0, "std": 0})
        b_mean = b_data.get("mean", 0)
        c_mean = c_data.get("mean", 0)
        b_std = b_data.get("std", 0)
        c_std = c_data.get("std", 0)
        delta = c_mean - b_mean

        # Status: improved, regressed, or same
        if b_mean == 0 and c_mean > 0:
            status = "NEW"
        elif abs(delta) < 0.01:
            status = "="
        elif delta > 0:
            status = "BETTER"
        else:
            status = "WORSE"

        # For std, higher is better (more discriminative)
        std_delta = c_std - b_std
        if std_delta > 0.01:
            status = "MORE VAR"

        print(f"{signal:<20} {b_mean:>10.3f} {c_mean:>10.3f} {delta:>+10.3f} {status:>10}")

    # Variance comparison (key metric for RL usefulness)
    print("\n" + "-" * 40)
    print("SIGNAL VARIANCE (higher = more useful for RL)")
    print("-" * 40)
    print(f"{'Signal':<20} {'Baseline Std':>12} {'Current Std':>12} {'Delta':>10}")
    print("-" * 55)

    for signal in signals:
        b_std = baseline["metrics"]["chromiumrl"].get(signal, {}).get("std", 0)
        c_std = current["metrics"]["chromiumrl"].get(signal, {}).get("std", 0)
        delta = c_std - b_std
        marker = " *" if delta > 0.01 else ""
        print(f"{signal:<20} {b_std:>12.3f} {c_std:>12.3f} {delta:>+10.3f}{marker}")

    # Visual metrics comparison
    print("\n" + "-" * 40)
    print("VISUAL METRICS")
    print("-" * 40)

    b_ssim = baseline["metrics"]["visual"]["ssim"]["mean"]
    c_ssim = current["metrics"]["visual"]["ssim"]["mean"]
    print(f"Our SSIM:      {b_ssim:.3f} -> {c_ssim:.3f} ({c_ssim - b_ssim:+.3f})")

    if baseline.get("official_d2c") and current.get("official_d2c"):
        b_off_ssim = baseline["official_d2c"]["ssim"]["mean"]
        c_off_ssim = current["official_d2c"]["ssim"]["mean"]
        print(f"Official SSIM: {b_off_ssim:.3f} -> {c_off_ssim:.3f} ({c_off_ssim - b_off_ssim:+.3f})")

        b_gap = b_ssim - b_off_ssim
        c_gap = c_ssim - c_off_ssim
        print(f"SSIM Gap:      {b_gap:.3f} -> {c_gap:.3f} (closer to 0 = better)")

    # Combined reward
    print("\n" + "-" * 40)
    print("COMBINED REWARD")
    print("-" * 40)

    b_combined = baseline["metrics"]["combined_reward"]["mean"]
    c_combined = current["metrics"]["combined_reward"]["mean"]
    delta = c_combined - b_combined
    pct = (delta / b_combined) * 100 if b_combined else 0

    print(f"Baseline: {b_combined:.3f}")
    print(f"Current:  {c_combined:.3f}")
    print(f"Delta:    {delta:+.3f} ({pct:+.1f}%)")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    improvements = []
    regressions = []

    # Check chromiumrl improvement
    if current["metrics"]["chromiumrl"]["total"]["mean"] > baseline["metrics"]["chromiumrl"]["total"]["mean"] + 0.01:
        improvements.append("ChromiumRL total improved")
    elif current["metrics"]["chromiumrl"]["total"]["mean"] < baseline["metrics"]["chromiumrl"]["total"]["mean"] - 0.01:
        regressions.append("ChromiumRL total regressed")

    # Check variance improvement
    for signal in ["compositor", "layout_timing", "cls_attribution", "touch_fidelity"]:
        if current["metrics"]["chromiumrl"][signal]["std"] > baseline["metrics"]["chromiumrl"][signal]["std"] + 0.01:
            improvements.append(f"{signal} variance increased (more discriminative)")

    # Check combined reward
    if c_combined > b_combined + 0.01:
        improvements.append("Combined reward improved")
    elif c_combined < b_combined - 0.01:
        regressions.append("Combined reward regressed")

    if improvements:
        print("\nImprovements:")
        for imp in improvements:
            print(f"  + {imp}")

    if regressions:
        print("\nRegressions:")
        for reg in regressions:
            print(f"  - {reg}")

    if not improvements and not regressions:
        print("\nNo significant changes detected.")

    # Recommendation
    print("\n" + "-" * 40)
    print("RECOMMENDATION")
    print("-" * 40)

    if len(improvements) > len(regressions):
        print("This version shows improvement. Consider keeping these changes.")
    elif len(regressions) > len(improvements):
        print("This version shows regression. Consider reverting these changes.")
    else:
        print("Mixed results. Investigate individual signal changes.")

    print()


def main():
    parser = argparse.ArgumentParser(description="Compare ChromiumRL versions")
    parser.add_argument("--baseline", required=True, help="Baseline version (e.g., v1)")
    parser.add_argument("--current-dir", type=Path, help="Directory with current results")
    parser.add_argument("--current-file", type=Path, help="JSON file with current metrics")
    parser.add_argument("--output", type=Path, help="Save comparison to JSON file")

    args = parser.parse_args()

    if not args.current_dir and not args.current_file:
        print("ERROR: Must specify either --current-dir or --current-file")
        sys.exit(1)

    # Load baseline
    baseline = load_baseline(args.baseline)

    # Load current
    if args.current_file:
        with open(args.current_file) as f:
            current = json.load(f)
    else:
        current = load_current_from_output(args.current_dir)

    # Compare
    compare_metrics(baseline, current)

    # Optionally save
    if args.output:
        comparison = {
            "baseline_version": args.baseline,
            "baseline": baseline,
            "current": current,
        }
        with open(args.output, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"Comparison saved to {args.output}")


if __name__ == "__main__":
    main()
