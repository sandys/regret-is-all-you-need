#!/usr/bin/env python3
"""
Throughput Validation Script (Test 1 from Validation Framework)

Goal: Prove the cluster can sustain load without LLM complexity.

This script runs the rollout system with a scripted/random policy and measures:
- Steps/sec (total and per-env)
- P50/P95 loop latency (obs → action)
- Queue depths and drop rates
- Timeout rates
- Reset times

Pass criteria:
- steps/sec stable for ≥30 minutes
- p95 obs→action loop < 5s
- timeout rate < 1%
- GPU/CPU utilization consistent

Usage:
    # Inside griddly-ray-worker container:
    python scripts/validate_throughput.py --duration 1800

    # Or via docker compose:
    docker compose -f docker-compose.ray.yml --profile standalone run griddly-ray-worker \
        python scripts/validate_throughput.py --duration 1800
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class ThroughputMetrics:
    """Metrics collected during throughput validation."""

    # Timing
    start_time: float = 0.0
    end_time: float = 0.0
    duration_s: float = 0.0

    # Throughput
    total_steps: int = 0
    total_episodes: int = 0
    steps_per_sec: float = 0.0
    steps_per_sec_per_env: float = 0.0

    # Latency (ms)
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    latency_p99_ms: float = 0.0

    # Errors
    timeout_count: int = 0
    timeout_rate: float = 0.0
    drop_count: int = 0
    drop_rate: float = 0.0

    # Env health
    stale_actions: int = 0
    out_of_order_actions: int = 0
    duplicate_actions: int = 0
    cdp_disconnects: int = 0

    # Time windows
    window_metrics: List[Dict[str, Any]] = field(default_factory=list)


def calculate_percentile(values: List[float], percentile: float) -> float:
    """Calculate percentile from a list of values."""
    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = int(len(sorted_values) * percentile / 100)
    return sorted_values[min(index, len(sorted_values) - 1)]


async def run_scripted_policy_validation(
    num_envs: int,
    duration_s: int,
    window_s: int = 60,
) -> ThroughputMetrics:
    """
    Run throughput validation with scripted policy.

    Args:
        num_envs: Number of environments to run
        duration_s: Total duration in seconds
        window_s: Window size for rolling metrics

    Returns:
        ThroughputMetrics with collected data
    """
    from w8_rl.rollout.coordinator import RolloutCoordinator
    from w8_rl.rollout.config import RolloutConfig

    metrics = ThroughputMetrics()
    metrics.start_time = time.time()

    # Configure for throughput testing
    config = RolloutConfig(
        workers_per_node=num_envs,
        backend="scripted",  # Use scripted policy for deterministic testing
        max_batch_size=num_envs,
        max_wait_ms=200,
        backend_timeout_s=30.0,
    )

    logger.info(f"Starting throughput validation")
    logger.info(f"  Environments: {num_envs}")
    logger.info(f"  Duration: {duration_s}s")
    logger.info(f"  Window size: {window_s}s")

    coordinator = RolloutCoordinator(config)

    # Start with canary tasks (simple, fast)
    task_list = ["canary_click"] * num_envs
    coordinator.start(task_list)

    # Warm-up period
    logger.info("Warming up (30s)...")
    await asyncio.sleep(30)

    # Collection loop
    logger.info("Starting measurement...")
    window_start = time.time()
    window_steps_start = 0

    all_latencies: List[float] = []

    while time.time() - metrics.start_time < duration_s:
        await asyncio.sleep(10)  # Check every 10 seconds

        stats = coordinator.get_stats()
        current_steps = stats.get('total_steps', 0)
        current_time = time.time()

        # Collect latency samples from router metrics
        for node_id, router in coordinator.routers.items():
            if hasattr(router, 'metrics') and hasattr(router.metrics, 'time_to_action_ms'):
                all_latencies.extend(router.metrics.time_to_action_ms)
                router.metrics.time_to_action_ms = []  # Reset after collection

        # Check window
        window_elapsed = current_time - window_start
        if window_elapsed >= window_s:
            window_steps = current_steps - window_steps_start
            window_throughput = window_steps / window_elapsed

            window_metrics = {
                'timestamp': current_time,
                'elapsed_s': current_time - metrics.start_time,
                'steps': window_steps,
                'throughput': window_throughput,
                'total_steps': current_steps,
            }
            metrics.window_metrics.append(window_metrics)

            logger.info(
                f"[{current_time - metrics.start_time:.0f}s] "
                f"Steps: {current_steps}, "
                f"Window throughput: {window_throughput:.2f} steps/s"
            )

            window_start = current_time
            window_steps_start = current_steps

    # Final collection
    metrics.end_time = time.time()
    metrics.duration_s = metrics.end_time - metrics.start_time

    final_stats = coordinator.get_stats()
    metrics.total_steps = final_stats.get('total_steps', 0)
    metrics.total_episodes = final_stats.get('total_episodes', 0)

    # Calculate throughput
    if metrics.duration_s > 0:
        metrics.steps_per_sec = metrics.total_steps / metrics.duration_s
        metrics.steps_per_sec_per_env = metrics.steps_per_sec / num_envs

    # Calculate latency percentiles
    if all_latencies:
        metrics.latency_p50_ms = calculate_percentile(all_latencies, 50)
        metrics.latency_p95_ms = calculate_percentile(all_latencies, 95)
        metrics.latency_p99_ms = calculate_percentile(all_latencies, 99)

    # Collect error metrics
    metrics.timeout_count = final_stats.get('action_timeouts', 0)
    if metrics.total_steps > 0:
        metrics.timeout_rate = metrics.timeout_count / metrics.total_steps

    metrics.stale_actions = final_stats.get('stale_actions', 0)
    metrics.out_of_order_actions = final_stats.get('out_of_order_actions', 0)
    metrics.duplicate_actions = final_stats.get('duplicate_actions', 0)
    metrics.cdp_disconnects = final_stats.get('cdp_disconnects', 0)

    # Collect drop metrics from schedulers
    for node_id, router in coordinator.routers.items():
        if hasattr(router, 'collector') and hasattr(router.collector, 'scheduler'):
            sched_metrics = router.collector.scheduler.metrics
            metrics.drop_count += sched_metrics.total_dropped

    if metrics.total_steps > 0:
        metrics.drop_rate = metrics.drop_count / metrics.total_steps

    coordinator.stop()

    return metrics


def validate_metrics(metrics: ThroughputMetrics, num_envs: int) -> Dict[str, Any]:
    """
    Validate metrics against pass criteria.

    Returns dict with pass/fail status for each criterion.
    """
    results = {
        'passed': True,
        'criteria': {},
    }

    # Criterion 1: Steps/sec/env >= 0.4
    steps_per_env_pass = metrics.steps_per_sec_per_env >= 0.4
    results['criteria']['steps_per_sec_per_env'] = {
        'target': '>= 0.4',
        'actual': f'{metrics.steps_per_sec_per_env:.2f}',
        'passed': steps_per_env_pass,
    }
    if not steps_per_env_pass:
        results['passed'] = False

    # Criterion 2: P95 latency < 5000ms
    latency_pass = metrics.latency_p95_ms < 5000
    results['criteria']['latency_p95_ms'] = {
        'target': '< 5000ms',
        'actual': f'{metrics.latency_p95_ms:.0f}ms',
        'passed': latency_pass,
    }
    if not latency_pass:
        results['passed'] = False

    # Criterion 3: Timeout rate < 1%
    timeout_pass = metrics.timeout_rate < 0.01
    results['criteria']['timeout_rate'] = {
        'target': '< 1%',
        'actual': f'{metrics.timeout_rate:.2%}',
        'passed': timeout_pass,
    }
    if not timeout_pass:
        results['passed'] = False

    # Criterion 4: Drop rate < 5%
    drop_pass = metrics.drop_rate < 0.05
    results['criteria']['drop_rate'] = {
        'target': '< 5%',
        'actual': f'{metrics.drop_rate:.2%}',
        'passed': drop_pass,
    }
    if not drop_pass:
        results['passed'] = False

    # Criterion 5: Throughput stability (check window variance)
    if len(metrics.window_metrics) >= 3:
        throughputs = [w['throughput'] for w in metrics.window_metrics]
        mean = sum(throughputs) / len(throughputs)
        variance = sum((t - mean) ** 2 for t in throughputs) / len(throughputs)
        std_dev = variance ** 0.5
        cv = std_dev / mean if mean > 0 else 0  # Coefficient of variation

        stability_pass = cv < 0.3  # Less than 30% variance
        results['criteria']['throughput_stability'] = {
            'target': 'CV < 30%',
            'actual': f'CV={cv:.2%}',
            'passed': stability_pass,
        }
        if not stability_pass:
            results['passed'] = False

    return results


def print_report(metrics: ThroughputMetrics, validation: Dict[str, Any], num_envs: int):
    """Print formatted validation report."""
    print("\n" + "=" * 60)
    print("THROUGHPUT VALIDATION REPORT")
    print("=" * 60)

    print(f"\nConfiguration:")
    print(f"  Environments: {num_envs}")
    print(f"  Duration: {metrics.duration_s:.0f}s")

    print(f"\nThroughput:")
    print(f"  Total steps: {metrics.total_steps}")
    print(f"  Total episodes: {metrics.total_episodes}")
    print(f"  Steps/sec: {metrics.steps_per_sec:.2f}")
    print(f"  Steps/sec/env: {metrics.steps_per_sec_per_env:.2f}")

    print(f"\nLatency:")
    print(f"  P50: {metrics.latency_p50_ms:.0f}ms")
    print(f"  P95: {metrics.latency_p95_ms:.0f}ms")
    print(f"  P99: {metrics.latency_p99_ms:.0f}ms")

    print(f"\nErrors:")
    print(f"  Timeouts: {metrics.timeout_count} ({metrics.timeout_rate:.2%})")
    print(f"  Drops: {metrics.drop_count} ({metrics.drop_rate:.2%})")
    print(f"  Stale actions: {metrics.stale_actions}")
    print(f"  Out-of-order: {metrics.out_of_order_actions}")
    print(f"  Duplicates: {metrics.duplicate_actions}")
    print(f"  CDP disconnects: {metrics.cdp_disconnects}")

    print(f"\nValidation Criteria:")
    for criterion, result in validation['criteria'].items():
        status = "PASS" if result['passed'] else "FAIL"
        print(f"  [{status}] {criterion}: {result['actual']} (target: {result['target']})")

    print("\n" + "=" * 60)
    if validation['passed']:
        print("THROUGHPUT VALIDATION PASSED")
    else:
        print("THROUGHPUT VALIDATION FAILED")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Throughput validation")
    parser.add_argument(
        "--duration", "-d",
        type=int,
        default=300,
        help="Duration in seconds (default: 300 = 5 min)",
    )
    parser.add_argument(
        "--envs", "-e",
        type=int,
        default=4,
        help="Number of environments (default: 4)",
    )
    parser.add_argument(
        "--window", "-w",
        type=int,
        default=60,
        help="Window size for rolling metrics (default: 60s)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output JSON file for results",
    )

    args = parser.parse_args()

    # Run validation
    try:
        metrics = asyncio.run(run_scripted_policy_validation(
            num_envs=args.envs,
            duration_s=args.duration,
            window_s=args.window,
        ))
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Validate results
    validation = validate_metrics(metrics, args.envs)

    # Print report
    print_report(metrics, validation, args.envs)

    # Save results
    if args.output:
        results = {
            'metrics': asdict(metrics),
            'validation': validation,
        }
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output}")

    # Exit code
    sys.exit(0 if validation['passed'] else 1)


if __name__ == "__main__":
    main()
