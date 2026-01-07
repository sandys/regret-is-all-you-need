#!/usr/bin/env python3
"""
SkyRL Eval-Only Runner.

Runs SWE-bench evaluation WITHOUT training - validates the RL environment
and scores agent performance on real tasks with the Android emulator.

IMPORTANT: Requires the Ray cluster with Android emulator to be running.

Usage:
    # Start cluster first
    ./skyrl start

    # Eval 5 instances
    ./skyrl eval -n 5

    # Eval single task
    ./skyrl eval --task django__django-10097

    # Save results
    ./skyrl eval -n 10 -o results.json

    # Stop cluster when done
    ./skyrl stop

References:
    - EvalOnlyEntrypoint: https://skyrl.readthedocs.io/en/latest/api/entrypoint.html
    - Mini-SWE-Agent: https://skyrl.readthedocs.io/en/latest/examples/mini_swe_agent.html
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Result from evaluating a single instance."""
    instance_id: str
    resolved: bool
    reward: float
    num_turns: int
    error: Optional[str] = None
    trajectory: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class EvalSummary:
    """Summary of evaluation run."""
    total_instances: int
    resolved: int
    failed: int
    errors: int
    avg_reward: float
    avg_turns: float
    results: List[EvalResult] = field(default_factory=list)

    @property
    def resolve_rate(self) -> float:
        if self.total_instances == 0:
            return 0.0
        return self.resolved / self.total_instances

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_instances": self.total_instances,
            "resolved": self.resolved,
            "failed": self.failed,
            "errors": self.errors,
            "resolve_rate": self.resolve_rate,
            "avg_reward": self.avg_reward,
            "avg_turns": self.avg_turns,
            "results": [
                {
                    "instance_id": r.instance_id,
                    "resolved": r.resolved,
                    "reward": r.reward,
                    "num_turns": r.num_turns,
                    "error": r.error,
                }
                for r in self.results
            ]
        }


class SWEBenchEvaluator:
    """
    Evaluator for SWE-bench instances using SkyRL environment.

    This mirrors SkyRL's eval-only flow:
    1. Load instances from dataset
    2. For each instance: restart emulator, run policy, compute reward
    3. Aggregate and report results

    CRITICAL: Uses SWEBenchGenerator which handles emulator restart between tasks.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        cdp_url: Optional[str] = None,
        android_container: Optional[str] = None,
        max_turns: int = 30,
        timeout_seconds: int = 600,
    ):
        self.config_path = config_path
        self.cdp_url = cdp_url or os.environ.get("CDP_URL", "http://android-sidecar-0:9224")
        self.android_container = android_container or os.environ.get("ANDROID_CONTAINER", "android-sidecar-0")
        self.max_turns = max_turns
        self.timeout_seconds = timeout_seconds

        # Load config if provided
        self.config = {}
        if config_path and Path(config_path).exists():
            import yaml
            with open(config_path) as f:
                self.config = yaml.safe_load(f)

        # Generator handles emulator restart (CRITICAL per CLAUDE.md)
        self._generator = None

    def _get_generator(self):
        """Get or create the SWEBenchGenerator with proper emulator config."""
        if self._generator is None:
            from swe_rl.skyrl.generator import SWEBenchGenerator

            # Get reward weights from config if available
            reward_weights = None
            if self.config and "generator" in self.config:
                reward_weights = self.config["generator"].get("reward_weights")

            self._generator = SWEBenchGenerator(
                max_turns=self.max_turns,
                cdp_url=self.cdp_url,
                docker_network="ray-swe-rl",  # Network from docker-compose.ray.yml
                android_container_name=self.android_container,
                reward_weights=reward_weights,
                restart_emulator=True,  # CRITICAL: Always restart between tasks
                emulator_warmup_seconds=60,
            )
            logger.info(f"Created SWEBenchGenerator with CDP: {self.cdp_url}, emulator: {self.android_container}")

        return self._generator

    def eval_instance(
        self,
        instance_id: str,
        problem_statement: str,
        policy_fn: Optional[callable] = None,
    ) -> EvalResult:
        """
        Evaluate a single SWE-bench instance.

        Uses SWEBenchGenerator which:
        1. Restarts the Android emulator (CRITICAL)
        2. Creates task container
        3. Runs the agent policy
        4. Computes multi-signal rewards via ChromiumRL

        Args:
            instance_id: The SWE-bench instance ID
            problem_statement: The problem description
            policy_fn: Optional policy function that returns actions given observations
                       If None, uses a simple "submit empty" baseline

        Returns:
            EvalResult with resolved status, reward, and trajectory
        """
        logger.info(f"Evaluating instance: {instance_id}")

        try:
            generator = self._get_generator()

            # Create sample dict as expected by generator
            sample = {
                "instance_id": instance_id,
                "problem_statement": problem_statement,
            }

            # Generate model responses (baseline or from policy)
            if policy_fn:
                # TODO: Integrate with actual LLM policy
                # For now, generate responses interactively
                model_responses = ["<submit></submit>"]  # Baseline
            else:
                # Baseline: submit empty patch (tests env flow)
                model_responses = ["<submit></submit>"]

            # Use generator which handles emulator restart
            trajectory_result = generator.generate(sample, model_responses)

            # Convert TrajectoryResult to EvalResult
            resolved = trajectory_result.success or trajectory_result.tests_passed
            reward = trajectory_result.final_reward

            return EvalResult(
                instance_id=instance_id,
                resolved=resolved,
                reward=reward,
                num_turns=trajectory_result.total_turns,
                error=trajectory_result.error,
                trajectory=trajectory_result.turns,
            )

        except Exception as e:
            logger.error(f"Error evaluating {instance_id}: {e}")
            return EvalResult(
                instance_id=instance_id,
                resolved=False,
                reward=0.0,
                num_turns=0,
                error=str(e),
            )

    def eval_instances(
        self,
        instances: List[Dict[str, Any]],
        policy_fn: Optional[callable] = None,
    ) -> EvalSummary:
        """
        Evaluate multiple instances and aggregate results.

        CRITICAL: Emulator is restarted between each instance via SWEBenchGenerator.
        This is mandatory per CLAUDE.md to ensure clean CDP connections.
        """
        results: List[EvalResult] = []

        for i, instance in enumerate(instances):
            instance_id = instance.get("instance_id", f"unknown_{i}")
            problem_statement = instance.get("problem_statement", "")

            logger.info(f"[{i+1}/{len(instances)}] Evaluating {instance_id}")

            result = self.eval_instance(
                instance_id=instance_id,
                problem_statement=problem_statement,
                policy_fn=policy_fn,
            )
            results.append(result)

            # Log progress
            status = "RESOLVED" if result.resolved else "FAILED"
            if result.error:
                status = f"ERROR: {result.error[:50]}"
            logger.info(f"  -> {status} (reward={result.reward:.3f}, turns={result.num_turns})")

        # Cleanup generator
        if self._generator:
            self._generator.close()
            self._generator = None

        # Compute summary
        resolved = sum(1 for r in results if r.resolved)
        errors = sum(1 for r in results if r.error)
        failed = len(results) - resolved - errors
        avg_reward = sum(r.reward for r in results) / len(results) if results else 0
        avg_turns = sum(r.num_turns for r in results) / len(results) if results else 0

        return EvalSummary(
            total_instances=len(results),
            resolved=resolved,
            failed=failed,
            errors=errors,
            avg_reward=avg_reward,
            avg_turns=avg_turns,
            results=results,
        )


def load_instances(
    dataset: Optional[str] = None,
    task: Optional[str] = None,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Load SWE-bench instances for evaluation."""

    if task:
        # Single task mode
        return [{
            "instance_id": task,
            "problem_statement": f"Fix the issue in {task}",  # Placeholder
        }]

    if dataset and Path(dataset).exists():
        # Load from parquet
        import pandas as pd
        df = pd.read_parquet(dataset)
        instances = df.head(limit).to_dict("records")
        return instances

    # Default: mock instances for testing
    logger.warning("No dataset provided, using mock instances")
    return [
        {"instance_id": f"mock_instance_{i}", "problem_statement": f"Mock problem {i}"}
        for i in range(min(limit, 5))
    ]


def run_eval(args: argparse.Namespace) -> EvalSummary:
    """Main eval runner."""

    # Load instances
    instances = load_instances(
        dataset=args.dataset,
        task=args.task,
        limit=args.instances,
    )

    logger.info(f"Loaded {len(instances)} instances for evaluation")

    # Create evaluator
    evaluator = SWEBenchEvaluator(
        config_path=args.config,
        max_turns=args.max_turns,
        timeout_seconds=args.timeout,
    )

    # Run evaluation (synchronous - emulator restart between each task)
    summary = evaluator.eval_instances(instances)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="SkyRL Eval-Only Runner for SWE-bench",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Smoke test with 5 mock instances
    python scripts/eval_skyrl.py --instances 5

    # Eval specific task
    python scripts/eval_skyrl.py --task django__django-10097

    # Eval from dataset
    python scripts/eval_skyrl.py --dataset data/swebench_val.parquet --instances 20

    # With custom config
    python scripts/eval_skyrl.py --config configs/skyrl/grpo_swebench.yaml --instances 10
        """
    )

    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/skyrl/grpo_swebench.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        help="Path to parquet dataset",
    )
    parser.add_argument(
        "--task", "-t",
        type=str,
        help="Single task ID to evaluate",
    )
    parser.add_argument(
        "--instances", "-n",
        type=int,
        default=5,
        help="Number of instances to evaluate (default: 5)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=30,
        help="Maximum turns per instance (default: 30)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout per instance in seconds (default: 600)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file for results (JSON)",
    )

    args = parser.parse_args()

    # Run evaluation
    summary = run_eval(args)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Total instances: {summary.total_instances}")
    print(f"  Resolved:        {summary.resolved} ({summary.resolve_rate:.1%})")
    print(f"  Failed:          {summary.failed}")
    print(f"  Errors:          {summary.errors}")
    print(f"  Avg reward:      {summary.avg_reward:.3f}")
    print(f"  Avg turns:       {summary.avg_turns:.1f}")
    print("=" * 60)

    # Print detailed reward breakdown per instance
    print("\n" + "=" * 60)
    print("REWARD BREAKDOWN PER INSTANCE")
    print("=" * 60)
    for result in summary.results:
        print(f"\n  Instance: {result.instance_id}")
        print(f"  Resolved: {result.resolved}")
        print(f"  Final Reward: {result.reward:.4f}")
        print(f"  Turns: {result.num_turns}")
        if result.error:
            print(f"  Error: {result.error}")

        if result.trajectory:
            # Get reward components from last turn's metadata
            last_turn = result.trajectory[-1] if result.trajectory else {}
            metadata = last_turn.get("metadata", {})
            components = metadata.get("reward_components", {})
            chromiumrl = metadata.get("chromiumrl", {})

            print("\n  Reward Components:")
            print("  -----------------")

            # Visual (screenshot diff)
            visual = components.get("visual", 0.0)
            print(f"    Visual (screenshot SSIM):    {visual:.4f}")

            # Semantic signals
            print("    Semantic signals:")
            print(f"      role_distribution:         {components.get('semantic_role_distribution', 0.0):.4f}")
            print(f"      text_content:              {components.get('semantic_text_content', 0.0):.4f}")
            print(f"      interactive:               {components.get('semantic_interactive', 0.0):.4f}")
            print(f"      landmarks:                 {components.get('semantic_landmarks', 0.0):.4f}")
            print(f"      hierarchical:              {components.get('semantic_hierarchical', 0.0):.4f}")
            print(f"      form_state:                {components.get('semantic_form_state', 0.0):.4f}")

            # ChromiumRL signals
            print("    ChromiumRL signals:")
            print(f"      layout_timing:             {components.get('chromiumrl_layout', 0.0):.4f}")
            print(f"      cls_attribution:           {components.get('chromiumrl_cls', 0.0):.4f}")
            print(f"      compositor:                {components.get('chromiumrl_compositor', 0.0):.4f}")
            print(f"      touch_fidelity:            {components.get('chromiumrl_touch', 0.0):.4f}")

            # Raw ChromiumRL values (before normalization)
            if chromiumrl:
                print("    Raw ChromiumRL values:")
                print(f"      layout_timing:             {chromiumrl.get('layout_timing', 'N/A')}")
                print(f"      cls_attribution:           {chromiumrl.get('cls_attribution', 'N/A')}")
                print(f"      compositor:                {chromiumrl.get('compositor', 'N/A')}")
                print(f"      touch_fidelity:            {chromiumrl.get('touch_fidelity', 'N/A')}")
                print(f"      total:                     {chromiumrl.get('total', 'N/A')}")

            # Patch similarity
            patch = components.get("patch_similarity", 0.0)
            print(f"    Patch similarity:            {patch:.4f}")

            # Web Vitals
            print("    Web Vitals:")
            print(f"      CLS:                       {components.get('cls', 0.0):.4f}")
            print(f"      LCP:                       {components.get('lcp', 0.0):.4f}")
            print(f"      INP:                       {components.get('inp', 0.0):.4f}")

            # Other signals
            print("    Other signals:")
            print(f"      console_errors:            {components.get('console_errors', 0.0):.4f}")
            print(f"      performance:               {components.get('performance', 0.0):.4f}")
            print(f"      layout_similarity:         {components.get('layout_similarity', 0.0):.4f}")
            print(f"      dom_structure:             {components.get('dom_structure', 0.0):.4f}")

    print("\n" + "=" * 60)

    # Save results if output specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(summary.to_dict(), f, indent=2)
        logger.info(f"Results saved to {args.output}")

    # Exit with appropriate code
    if summary.errors > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
