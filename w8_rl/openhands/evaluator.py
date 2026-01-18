"""
OpenHands Evaluator with Best-of-K Support.

Orchestrates OpenHands agent execution with multi-signal reward collection.
Supports best-of-K / pass@K evaluation for SWE-bench.
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent import OpenHandsAgent, AgentResult
from .reward_collector import RewardCollector, RewardBundle

logger = logging.getLogger(__name__)


@dataclass
class BestOfKConfig:
    """Configuration for best-of-K evaluation."""

    k: int = 5
    temperature_schedule: List[float] = field(
        default_factory=lambda: [0.0, 0.2, 0.4, 0.6, 0.8]
    )

    def get_temperature(self, attempt: int) -> float:
        """Get temperature for a specific attempt."""
        if attempt < len(self.temperature_schedule):
            return self.temperature_schedule[attempt]
        return self.temperature_schedule[-1]


@dataclass
class SampleResult:
    """Result from a single attempt."""

    attempt: int
    temperature: float
    agent_result: AgentResult
    rewards: RewardBundle
    patch: str = ""

    @property
    def is_resolved(self) -> bool:
        return self.rewards.is_resolved

    @property
    def combined_reward(self) -> float:
        return self.rewards.combined

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt": self.attempt,
            "temperature": self.temperature,
            "patch_length": len(self.patch),
            "agent_iterations": self.agent_result.num_iterations,
            "agent_duration_seconds": self.agent_result.duration_seconds,
            "agent_exit_reason": self.agent_result.exit_reason,
            "is_resolved": self.is_resolved,
            "combined_reward": self.combined_reward,
            "rewards": self.rewards.to_dict(),
        }


@dataclass
class BestOfKResult:
    """Result from best-of-K evaluation on a single instance."""

    instance_id: str
    samples: List[SampleResult] = field(default_factory=list)

    # Computed properties
    total_attempts: int = 0
    valid_attempts: int = 0  # Attempts where all rewards generated
    failed_attempts: int = 0  # Attempts where reward generation failed

    @property
    def any_resolved(self) -> bool:
        """True if any attempt resolved the task."""
        return any(s.is_resolved for s in self.samples)

    @property
    def pass_at_k(self) -> float:
        """Fraction of attempts that resolved."""
        if not self.samples:
            return 0.0
        return sum(1 for s in self.samples if s.is_resolved) / len(self.samples)

    @property
    def best_attempt(self) -> Optional[SampleResult]:
        """Best attempt by (resolved, combined_reward)."""
        if not self.samples:
            return None
        return max(self.samples, key=lambda s: (s.is_resolved, s.combined_reward))

    @property
    def best_reward(self) -> float:
        """Best combined reward across attempts."""
        if not self.samples:
            return 0.0
        return max(s.combined_reward for s in self.samples)

    def to_dict(self) -> Dict[str, Any]:
        best = self.best_attempt
        return {
            "instance_id": self.instance_id,
            "total_attempts": self.total_attempts,
            "valid_attempts": self.valid_attempts,
            "failed_attempts": self.failed_attempts,
            "any_resolved": self.any_resolved,
            "pass_at_k": self.pass_at_k,
            "best_reward": self.best_reward,
            "best_attempt_index": best.attempt if best else None,
            "attempts": [s.to_dict() for s in self.samples],
        }


@dataclass
class EvaluationSummary:
    """Summary of full evaluation run."""

    total_instances: int = 0
    resolved_instances: int = 0
    total_attempts: int = 0
    valid_attempts: int = 0
    failed_attempts: int = 0

    # Reward generation health
    visual_generated: int = 0
    semantic_generated: int = 0
    chromiumrl_generated: int = 0
    patch_generated: int = 0
    test_generated: int = 0

    # Pass@K metrics
    pass_at_1: float = 0.0
    pass_at_3: float = 0.0
    pass_at_5: float = 0.0

    # Average rewards
    avg_visual: float = 0.0
    avg_semantic: float = 0.0
    avg_chromiumrl: float = 0.0
    avg_patch: float = 0.0
    avg_test_pass_rate: float = 0.0
    avg_combined: float = 0.0

    results: List[BestOfKResult] = field(default_factory=list)
    start_time: str = ""
    end_time: str = ""
    duration_seconds: float = 0.0

    def compute_metrics(self):
        """Compute summary metrics from results."""
        if not self.results:
            return

        self.total_instances = len(self.results)
        self.resolved_instances = sum(1 for r in self.results if r.any_resolved)

        # Count attempts and reward generation
        all_samples = [s for r in self.results for s in r.samples]
        self.total_attempts = len(all_samples)

        for s in all_samples:
            if s.rewards.is_valid():
                self.valid_attempts += 1
            else:
                self.failed_attempts += 1

            if s.rewards.visual is not None:
                self.visual_generated += 1
            if s.rewards.semantic is not None:
                self.semantic_generated += 1
            if s.rewards.chromiumrl is not None:
                self.chromiumrl_generated += 1
            if s.rewards.patch_similarity is not None:
                self.patch_generated += 1
            if s.rewards.test_result is not None:
                self.test_generated += 1

        # Compute pass@K
        self.pass_at_1 = self._compute_pass_at_k(1)
        self.pass_at_3 = self._compute_pass_at_k(3)
        self.pass_at_5 = self._compute_pass_at_k(5)

        # Compute average rewards (from valid attempts only)
        valid_samples = [s for s in all_samples if s.rewards.is_valid()]
        if valid_samples:
            self.avg_visual = sum(s.rewards.visual or 0 for s in valid_samples) / len(valid_samples)
            self.avg_semantic = sum(
                s.rewards.semantic.total if s.rewards.semantic else 0
                for s in valid_samples
            ) / len(valid_samples)
            self.avg_chromiumrl = sum(
                s.rewards.chromiumrl.total if s.rewards.chromiumrl else 0
                for s in valid_samples
            ) / len(valid_samples)
            self.avg_patch = sum(s.rewards.patch_similarity or 0 for s in valid_samples) / len(valid_samples)
            self.avg_test_pass_rate = sum(s.rewards.test_pass_rate for s in valid_samples) / len(valid_samples)
            self.avg_combined = sum(s.combined_reward for s in valid_samples) / len(valid_samples)

    def _compute_pass_at_k(self, k: int) -> float:
        """Compute pass@k metric."""
        if not self.results:
            return 0.0

        passed = 0
        for r in self.results:
            # Check if any of first k attempts resolved
            first_k = r.samples[:k]
            if any(s.is_resolved for s in first_k):
                passed += 1

        return passed / len(self.results)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": {
                "total_instances": self.total_instances,
                "resolved_instances": self.resolved_instances,
                "resolve_rate": self.resolved_instances / self.total_instances if self.total_instances else 0,
                "total_attempts": self.total_attempts,
                "valid_attempts": self.valid_attempts,
                "failed_attempts": self.failed_attempts,
            },
            "reward_health": {
                "visual": {"generated": self.visual_generated, "total": self.total_attempts, "rate": self.visual_generated / self.total_attempts if self.total_attempts else 0},
                "semantic": {"generated": self.semantic_generated, "total": self.total_attempts, "rate": self.semantic_generated / self.total_attempts if self.total_attempts else 0},
                "chromiumrl": {"generated": self.chromiumrl_generated, "total": self.total_attempts, "rate": self.chromiumrl_generated / self.total_attempts if self.total_attempts else 0},
                "patch_similarity": {"generated": self.patch_generated, "total": self.total_attempts, "rate": self.patch_generated / self.total_attempts if self.total_attempts else 0},
                "test": {"generated": self.test_generated, "total": self.total_attempts, "rate": self.test_generated / self.total_attempts if self.total_attempts else 0},
            },
            "pass_at_k": {
                "pass@1": self.pass_at_1,
                "pass@3": self.pass_at_3,
                "pass@5": self.pass_at_5,
            },
            "average_rewards": {
                "visual": self.avg_visual,
                "semantic": self.avg_semantic,
                "chromiumrl": self.avg_chromiumrl,
                "patch_similarity": self.avg_patch,
                "test_pass_rate": self.avg_test_pass_rate,
                "combined": self.avg_combined,
            },
            "timing": {
                "start_time": self.start_time,
                "end_time": self.end_time,
                "duration_seconds": self.duration_seconds,
            },
            "instances": [r.to_dict() for r in self.results],
        }

    def print_report(self) -> str:
        """Generate human-readable summary report."""
        lines = [
            "=" * 80,
            "                         EVALUATION SUMMARY",
            "=" * 80,
            f"Total Instances:        {self.total_instances}",
            f"Total Attempts:         {self.total_attempts}",
            "",
            "REWARD GENERATION HEALTH:",
            "-" * 25,
            f"Visual (SSIM):          {self.visual_generated}/{self.total_attempts} generated ({100*self.visual_generated/self.total_attempts:.0f}%)" if self.total_attempts else "Visual: N/A",
            f"Semantic:               {self.semantic_generated}/{self.total_attempts} generated ({100*self.semantic_generated/self.total_attempts:.0f}%)" if self.total_attempts else "Semantic: N/A",
            f"ChromiumRL:             {self.chromiumrl_generated}/{self.total_attempts} generated ({100*self.chromiumrl_generated/self.total_attempts:.0f}%)" if self.total_attempts else "ChromiumRL: N/A",
            f"Patch Similarity:       {self.patch_generated}/{self.total_attempts} generated ({100*self.patch_generated/self.total_attempts:.0f}%)" if self.total_attempts else "Patch: N/A",
            f"Test (is_resolved):     {self.test_generated}/{self.total_attempts} generated ({100*self.test_generated/self.total_attempts:.0f}%)" if self.total_attempts else "Test: N/A",
            "",
            f"OVERALL:                {self.valid_attempts}/{self.total_attempts} fully valid ({100*self.valid_attempts/self.total_attempts:.0f}%)" if self.total_attempts else "OVERALL: N/A",
            f"FAILED ATTEMPTS:        {self.failed_attempts}",
            "",
            "PASS@K RESULTS:",
            "-" * 15,
            f"pass@1:                 {self.resolved_instances}/{self.total_instances} ({100*self.pass_at_1:.1f}%)" if self.total_instances else "pass@1: N/A",
            f"pass@3:                 ({100*self.pass_at_3:.1f}%)",
            f"pass@5:                 ({100*self.pass_at_5:.1f}%)",
            "",
            "AVERAGE REWARDS (valid attempts only):",
            "-" * 38,
            f"Visual:                 {self.avg_visual:.4f}",
            f"Semantic:               {self.avg_semantic:.4f}",
            f"ChromiumRL:             {self.avg_chromiumrl:.4f}",
            f"Patch Similarity:       {self.avg_patch:.4f}",
            f"Test Pass Rate:         {self.avg_test_pass_rate:.4f}",
            f"Combined:               {self.avg_combined:.4f}",
            "",
            f"RESOLVED INSTANCES:     {self.resolved_instances}/{self.total_instances} ({100*self.resolved_instances/self.total_instances:.1f}%)" if self.total_instances else "RESOLVED: N/A",
            f"Duration:               {self.duration_seconds:.1f}s",
            "=" * 80,
        ]
        return "\n".join(lines)


class OpenHandsEvaluator:
    """
    Evaluator combining OpenHands agent with multi-signal rewards.

    Supports best-of-K evaluation with temperature scheduling.
    """

    def __init__(
        self,
        agent: OpenHandsAgent,
        reward_collector: RewardCollector,
        best_of_k_config: Optional[BestOfKConfig] = None,
        output_dir: str = "output",
        run_design2code_official: bool = False,
    ):
        """
        Initialize evaluator.

        Args:
            agent: OpenHands agent wrapper
            reward_collector: Multi-signal reward collector
            best_of_k_config: Best-of-K configuration (default: K=5)
            output_dir: Directory for output files
            run_design2code_official: If True, also run official Design2Code evaluation
        """
        self.agent = agent
        self.reward_collector = reward_collector
        self.config = best_of_k_config or BestOfKConfig()
        self.output_dir = Path(output_dir)
        self.run_design2code_official = run_design2code_official

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"OpenHandsEvaluator initialized: K={self.config.k}, "
            f"output_dir={self.output_dir}"
        )

    async def evaluate_instance(
        self,
        instance_id: str,
        problem_statement: str,
        gold_patch: str,
        fail_to_pass: str,
        pass_to_pass: str,
        repo: str,
        base_commit: Optional[str] = None,
        serve_cmd: Optional[str] = None,
        serve_port: int = 8000,
        visual_test_url: Optional[str] = None,
        hints_text: Optional[str] = None,
        task_type: Optional[str] = None,
        reference_image_path: Optional[str] = None,
        reference_html_path: Optional[str] = None,
        test_patch: Optional[str] = None,
    ) -> BestOfKResult:
        """
        Evaluate a single instance with best-of-K sampling.

        For each attempt:
        1. Run OpenHands agent to produce patch
        2. Collect all 5 reward signals
        3. Track is_resolved from tests

        Args:
            instance_id: SWE-bench instance ID
            problem_statement: Problem description
            gold_patch: Reference patch from SWE-bench
            fail_to_pass: FAIL_TO_PASS test list
            pass_to_pass: PASS_TO_PASS test list
            repo: Repository name
            base_commit: Git commit (optional)
            serve_cmd: Dev server command (optional)
            serve_port: Dev server port
            hints_text: Optional hints for agent

        Returns:
            BestOfKResult with all attempts
        """
        result = BestOfKResult(instance_id=instance_id)
        result.total_attempts = self.config.k

        # Detect Design2Code tasks
        is_design2code = (
            task_type == "design2code" or
            instance_id.startswith("design2code_")
        )

        logger.info(f"Evaluating {instance_id} with K={self.config.k} (design2code={is_design2code})")

        for k in range(self.config.k):
            temperature = self.config.get_temperature(k)
            logger.info(f"Attempt {k+1}/{self.config.k} (temp={temperature})")

            # 1. Run agent to get output
            if is_design2code and reference_image_path:
                # Design2Code: Use Gemini vision to generate HTML
                agent_result = await self.agent.solve_design2code(
                    instance_id=instance_id,
                    reference_image_path=reference_image_path,
                    problem_statement=problem_statement,
                    temperature=temperature,
                )
            else:
                # SWE-bench: Use OpenHands to generate patch
                agent_result = await self.agent.solve(
                    instance_id=instance_id,
                    problem_statement=problem_statement,
                    base_commit=base_commit,
                    repo=repo,
                    temperature=temperature,
                    hints_text=hints_text,
                )

            # 2. Collect rewards
            if is_design2code and reference_image_path:
                # Design2Code: Visual comparison rewards
                rewards = await self.reward_collector.collect_design2code(
                    instance_id=instance_id,
                    generated_html=agent_result.patch,
                    reference_image_path=reference_image_path,
                    attempt=k + 1,
                    temperature=temperature,
                    run_official_eval=self.run_design2code_official,
                    reference_html_path=reference_html_path,
                )
            else:
                # SWE-bench: Standard rewards
                # CRITICAL: test_patch MUST be passed to add FAIL_TO_PASS test cases
                rewards = await self.reward_collector.collect(
                    instance_id=instance_id,
                    problem_statement=problem_statement,
                    patch=agent_result.patch,
                    gold_patch=gold_patch,
                    fail_to_pass=fail_to_pass,
                    pass_to_pass=pass_to_pass,
                    repo=repo,
                    serve_cmd=serve_cmd,
                    serve_port=serve_port,
                    visual_test_url=visual_test_url,
                    attempt=k + 1,
                    temperature=temperature,
                    test_patch=test_patch,
                )

            # 3. Create sample result
            sample = SampleResult(
                attempt=k + 1,
                temperature=temperature,
                agent_result=agent_result,
                rewards=rewards,
                patch=agent_result.patch,
            )

            result.samples.append(sample)

            # Track valid/failed
            if rewards.is_valid():
                result.valid_attempts += 1
            else:
                result.failed_attempts += 1
                logger.warning(f"Attempt {k+1} reward validation failed: {rewards.validation_issues}")

            # Log progress
            logger.info(
                f"Attempt {k+1}: resolved={sample.is_resolved}, "
                f"reward={sample.combined_reward:.4f}, "
                f"valid={rewards.is_valid()}"
            )

        # Save instance results
        self._save_instance_results(result)

        logger.info(
            f"Instance {instance_id} complete: "
            f"resolved={result.any_resolved}, "
            f"pass@K={result.pass_at_k:.2f}, "
            f"best_reward={result.best_reward:.4f}"
        )

        return result

    async def evaluate_dataset(
        self,
        instances: List[Dict[str, Any]],
    ) -> EvaluationSummary:
        """
        Evaluate multiple instances.

        Args:
            instances: List of SWE-bench instance dicts

        Returns:
            EvaluationSummary with all results
        """
        summary = EvaluationSummary()
        summary.start_time = datetime.now().isoformat()

        logger.info(f"Starting evaluation of {len(instances)} instances")

        for i, instance in enumerate(instances):
            instance_id = instance.get("instance_id", f"unknown_{i}")
            logger.info(f"[{i+1}/{len(instances)}] Evaluating {instance_id}")

            try:
                result = await self.evaluate_instance(
                    instance_id=instance_id,
                    problem_statement=instance.get("problem_statement", ""),
                    gold_patch=instance.get("patch", ""),
                    fail_to_pass=instance.get("FAIL_TO_PASS") or instance.get("fail_to_pass", ""),
                    pass_to_pass=instance.get("PASS_TO_PASS") or instance.get("pass_to_pass", ""),
                    repo=instance.get("repo", ""),
                    base_commit=instance.get("base_commit"),
                    serve_cmd=instance.get("serve_cmd"),
                    serve_port=instance.get("serve_port", 8000),
                    visual_test_url=instance.get("visual_test_url"),
                    hints_text=instance.get("hints_text"),
                    # Design2Code specific
                    task_type=instance.get("task_type"),
                    reference_image_path=instance.get("reference_image_path"),
                    reference_html_path=instance.get("reference_html_path"),  # For official eval
                    # SWE-bench test patch - CRITICAL for test rewards
                    test_patch=instance.get("test_patch"),
                )
                summary.results.append(result)

            except Exception as e:
                logger.error(f"Error evaluating {instance_id}: {e}")
                # Create failed result
                failed_result = BestOfKResult(instance_id=instance_id)
                failed_result.total_attempts = self.config.k
                failed_result.failed_attempts = self.config.k
                summary.results.append(failed_result)

        summary.end_time = datetime.now().isoformat()
        summary.duration_seconds = (
            datetime.fromisoformat(summary.end_time) -
            datetime.fromisoformat(summary.start_time)
        ).total_seconds()

        # Compute summary metrics
        summary.compute_metrics()

        # Save summary
        self._save_summary(summary)

        # Print report
        report = summary.print_report()
        logger.info(f"\n{report}")

        return summary

    def _save_instance_results(self, result: BestOfKResult):
        """Save results for a single instance."""
        instance_dir = self.output_dir / "instances" / result.instance_id
        instance_dir.mkdir(parents=True, exist_ok=True)

        # Save JSON
        with open(instance_dir / "result.json", "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        # Save patches
        for sample in result.samples:
            attempt_dir = instance_dir / f"attempt_{sample.attempt}"
            attempt_dir.mkdir(exist_ok=True)

            with open(attempt_dir / "agent_patch.diff", "w") as f:
                f.write(sample.patch)

            with open(attempt_dir / "rewards.json", "w") as f:
                json.dump(sample.rewards.to_dict(), f, indent=2)

    def _save_summary(self, summary: EvaluationSummary):
        """Save evaluation summary."""
        # JSON summary
        with open(self.output_dir / "summary.json", "w") as f:
            json.dump(summary.to_dict(), f, indent=2)

        # Text report
        with open(self.output_dir / "summary.txt", "w") as f:
            f.write(summary.print_report())

        logger.info(f"Results saved to {self.output_dir}")

    def close(self):
        """Clean up resources."""
        self.agent.close()
        self.reward_collector.close()
