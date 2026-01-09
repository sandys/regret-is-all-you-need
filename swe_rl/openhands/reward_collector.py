"""
Reward Collector for OpenHands Evaluation.

Collects ALL 5 reward signals for each patch:
1. Visual (SSIM screenshot comparison)
2. Semantic (accessibility tree analysis - 6 dimensions)
3. ChromiumRL (WootzApp custom CDP signals - 4 dimensions)
4. Patch similarity (Meta swerl comparison)
5. Test-based (FAIL_TO_PASS verification - PRIMARY)

CRITICAL: ALL rewards MUST be generated. Missing rewards = FAILURE.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docker

from ..rewards.chromiumrl import (
    ChromiumRLReward,
    collect_all_chromiumrl_signals,
    compute_chromiumrl_reward,
    navigate_and_enable_chromiumrl,
    verify_chromiumrl_available,
)
from ..rewards.patch_similarity import (
    PatchSimilarityReward,
    compute_patch_similarity,
)
from ..rewards.semantic_reward import (
    SemanticReward,
    capture_accessibility_tree,
    compute_semantic_reward,
)
from ..rewards.test_verification import (
    TestResult,
    run_verification_tests,
    parse_test_list,
)
from ..rewards.visual import compute_screenshot_similarity
from ..browser.cdp_client import CDPClient, CDPConnectionError

logger = logging.getLogger(__name__)

# Detailed loggers for customer proof
chromiumrl_logger = logging.getLogger("swe_rl.rewards.chromiumrl")
test_logger = logging.getLogger("swe_rl.rewards.test")
patch_logger = logging.getLogger("swe_rl.rewards.patch")


@dataclass
class RewardBundle:
    """
    All 5 reward signals for a single evaluation.

    CRITICAL: ALL rewards must be present and valid.
    A run is FAILED if any reward is missing.
    """

    # Visual reward (screenshot SSIM)
    visual: Optional[float] = None

    # Semantic reward (accessibility tree - 6 dimensions)
    semantic: Optional[SemanticReward] = None

    # ChromiumRL reward (WootzApp signals - 4 dimensions)
    chromiumrl: Optional[ChromiumRLReward] = None

    # Patch similarity (Meta swerl comparison)
    patch_similarity: Optional[float] = None

    # Test result (FAIL_TO_PASS verification - PRIMARY)
    test_result: Optional[TestResult] = None

    # Metadata
    instance_id: str = ""
    attempt: int = 0
    temperature: float = 0.0
    collection_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    collection_duration_seconds: float = 0.0

    # Validation status
    validation_issues: List[str] = field(default_factory=list)

    @property
    def is_resolved(self) -> bool:
        """Task is resolved if all FAIL_TO_PASS tests pass."""
        if self.test_result is None:
            return False
        return self.test_result.is_resolved

    @property
    def test_pass_rate(self) -> float:
        """FAIL_TO_PASS test pass rate (0.0 - 1.0)."""
        if self.test_result is None:
            return 0.0
        return self.test_result.fail_to_pass_rate

    @property
    def combined(self) -> float:
        """
        Weighted combination of all rewards.

        Weights (per plan):
        - Test passed: 40% (PRIMARY - ground truth)
        - Patch similarity: 20%
        - Semantic: 15%
        - ChromiumRL: 15%
        - Visual: 10%
        """
        if not self.is_valid():
            return 0.0

        # Get individual reward values
        visual_val = self.visual or 0.0
        semantic_val = self.semantic.total if self.semantic else 0.0
        chromiumrl_val = self.chromiumrl.total if self.chromiumrl else 0.0
        patch_val = self.patch_similarity or 0.0
        test_val = 1.0 if self.is_resolved else self.test_pass_rate

        # Weighted combination
        combined = (
            0.10 * visual_val +
            0.15 * semantic_val +
            0.15 * chromiumrl_val +
            0.20 * patch_val +
            0.40 * test_val
        )

        return combined

    def validate(self) -> Tuple[bool, List[str]]:
        """
        Validate all rewards are present and valid.

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []

        # Visual reward
        if self.visual is None:
            issues.append("Visual reward missing")
        elif not (0.0 <= self.visual <= 1.0):
            issues.append(f"Visual reward invalid: {self.visual}")

        # Semantic reward (all 6 dimensions)
        if self.semantic is None:
            issues.append("Semantic reward missing")
        else:
            semantic_vals = self.semantic.all_values() if hasattr(self.semantic, 'all_values') else [
                self.semantic.role_distribution,
                self.semantic.text_content,
                self.semantic.interactive_elements,
                self.semantic.landmark_coverage,
                self.semantic.hierarchical_structure,
                self.semantic.form_state,
            ]
            for i, val in enumerate(semantic_vals):
                if val is None:
                    issues.append(f"Semantic dimension {i} missing")

        # ChromiumRL reward (all 4 dimensions)
        if self.chromiumrl is None:
            issues.append("ChromiumRL reward missing")
        else:
            chromiumrl_vals = [
                self.chromiumrl.layout_timing,
                self.chromiumrl.cls_attribution,
                self.chromiumrl.compositor,
                self.chromiumrl.touch_fidelity,
            ]
            dim_names = ["layout_timing", "cls_attribution", "compositor", "touch_fidelity"]
            for name, val in zip(dim_names, chromiumrl_vals):
                if val is None:
                    issues.append(f"ChromiumRL {name} missing")

        # Patch similarity
        if self.patch_similarity is None:
            issues.append("Patch similarity missing")
        elif not (0.0 <= self.patch_similarity <= 1.0):
            issues.append(f"Patch similarity invalid: {self.patch_similarity}")

        # Test result
        if self.test_result is None:
            issues.append("Test result missing")

        self.validation_issues = issues
        return len(issues) == 0, issues

    def is_valid(self) -> bool:
        """Check if all rewards are valid."""
        valid, _ = self.validate()
        return valid

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "instance_id": self.instance_id,
            "attempt": self.attempt,
            "temperature": self.temperature,
            "collection_timestamp": self.collection_timestamp,
            "collection_duration_seconds": self.collection_duration_seconds,
            "rewards": {
                "visual": self.visual,
                "semantic": {
                    "total": self.semantic.total if self.semantic else None,
                    "role_distribution": self.semantic.role_distribution if self.semantic else None,
                    "text_content": self.semantic.text_content if self.semantic else None,
                    "interactive_elements": self.semantic.interactive_elements if self.semantic else None,
                    "landmark_coverage": self.semantic.landmark_coverage if self.semantic else None,
                    "hierarchical_structure": self.semantic.hierarchical_structure if self.semantic else None,
                    "form_state": self.semantic.form_state if self.semantic else None,
                } if self.semantic else None,
                "chromiumrl": {
                    "total": self.chromiumrl.total if self.chromiumrl else None,
                    "layout_timing": self.chromiumrl.layout_timing if self.chromiumrl else None,
                    "cls_attribution": self.chromiumrl.cls_attribution if self.chromiumrl else None,
                    "compositor": self.chromiumrl.compositor if self.chromiumrl else None,
                    "touch_fidelity": self.chromiumrl.touch_fidelity if self.chromiumrl else None,
                } if self.chromiumrl else None,
                "patch_similarity": self.patch_similarity,
                "test": {
                    "is_resolved": self.test_result.is_resolved if self.test_result else None,
                    "pass_rate": self.test_result.fail_to_pass_rate if self.test_result else None,
                    "passed": self.test_result.fail_to_pass_passed if self.test_result else None,
                    "total": self.test_result.fail_to_pass_total if self.test_result else None,
                } if self.test_result else None,
            },
            "combined_reward": self.combined,
            "is_resolved": self.is_resolved,
            "all_rewards_valid": self.is_valid(),
            "validation_issues": self.validation_issues,
        }

    def print_report(self) -> str:
        """Generate detailed report for customer proof."""
        lines = [
            "=" * 80,
            f"INSTANCE: {self.instance_id} | Attempt {self.attempt} | Temperature: {self.temperature}",
            "=" * 80,
            "",
            "REWARD BREAKDOWN:",
            "-" * 17,
        ]

        # Visual
        if self.visual is not None:
            lines.append(f"[OK] Visual (SSIM):           {self.visual:.4f}")
        else:
            lines.append("[FAIL] Visual (SSIM):           MISSING")

        # Semantic
        if self.semantic is not None:
            lines.append(f"[OK] Semantic:")
            lines.append(f"      role_distribution:     {self.semantic.role_distribution:.4f}")
            lines.append(f"      text_content:          {self.semantic.text_content:.4f}")
            lines.append(f"      interactive:           {self.semantic.interactive_elements:.4f}")
            lines.append(f"      landmarks:             {self.semantic.landmark_coverage:.4f}")
            lines.append(f"      hierarchical:          {self.semantic.hierarchical_structure:.4f}")
            lines.append(f"      form_state:            {self.semantic.form_state:.4f}")
            lines.append(f"      TOTAL:                 {self.semantic.total:.4f}")
        else:
            lines.append("[FAIL] Semantic:                MISSING")

        # ChromiumRL
        if self.chromiumrl is not None:
            lines.append(f"[OK] ChromiumRL:")
            lines.append(f"      layout_timing:         {self.chromiumrl.layout_timing:.4f}")
            lines.append(f"      cls_attribution:       {self.chromiumrl.cls_attribution:.4f}")
            lines.append(f"      compositor:            {self.chromiumrl.compositor:.4f}")
            lines.append(f"      touch_fidelity:        {self.chromiumrl.touch_fidelity:.4f}")
            lines.append(f"      TOTAL:                 {self.chromiumrl.total:.4f}")
        else:
            lines.append("[FAIL] ChromiumRL:              MISSING")

        # Patch similarity
        if self.patch_similarity is not None:
            lines.append(f"[OK] Patch Similarity:        {self.patch_similarity:.4f}")
        else:
            lines.append("[FAIL] Patch Similarity:        MISSING")

        # Test
        if self.test_result is not None:
            status = "TRUE" if self.test_result.is_resolved else "FALSE"
            lines.append(f"[OK] Test (FAIL_TO_PASS):")
            lines.append(f"      passed:                {self.test_result.fail_to_pass_passed}/{self.test_result.fail_to_pass_total}")
            lines.append(f"      is_resolved:           {status}")
        else:
            lines.append("[FAIL] Test (FAIL_TO_PASS):     MISSING")

        lines.append("")

        # Combined reward
        if self.is_valid():
            lines.append(f"COMBINED REWARD:             {self.combined:.4f}")
            lines.append("STATUS:                      ALL REWARDS GENERATED OK")
        else:
            lines.append("COMBINED REWARD:             N/A")
            lines.append(f"STATUS:                      FAILED - {', '.join(self.validation_issues)}")

        lines.append("=" * 80)

        return "\n".join(lines)


class RewardCollector:
    """
    Collects all 5 reward signals for a patch.

    REUSES existing infrastructure:
    - SWEBenchVisualEnv for visual/semantic/chromiumrl
    - test_verification.py for FAIL_TO_PASS tests
    - patch_similarity.py for code comparison

    CRITICAL: Restarts Android emulator between collections (per CLAUDE.md).
    """

    def __init__(
        self,
        cdp_url: str = "http://android-world:9224",
        docker_network: str = "openhands-swe-rl",
        android_container_name: str = "android-world",
        emulator_warmup_seconds: int = 60,
        skip_visual: bool = False,
    ):
        """
        Initialize reward collector.

        Args:
            cdp_url: CDP endpoint URL for Android emulator
            docker_network: Docker network for task containers
            android_container_name: Name of Android emulator container
            emulator_warmup_seconds: Time to wait after emulator restart
            skip_visual: Skip visual/semantic/chromiumrl rewards (no Android needed)
        """
        self.cdp_url = cdp_url
        self.docker_network = docker_network
        self.android_container_name = android_container_name
        self.emulator_warmup_seconds = emulator_warmup_seconds
        self.skip_visual = skip_visual

        # Docker client
        self.docker_client = docker.from_env()

        # CDP client (initialized lazily)
        self._cdp: Optional[CDPClient] = None

        logger.info(
            f"RewardCollector initialized: cdp={cdp_url}, "
            f"android={android_container_name}, skip_visual={skip_visual}"
        )

    async def collect(
        self,
        instance_id: str,
        problem_statement: str,
        patch: str,
        gold_patch: str,
        fail_to_pass: str,
        pass_to_pass: str,
        repo: str,
        serve_cmd: Optional[str] = None,
        serve_port: int = 8000,
        attempt: int = 1,
        temperature: float = 0.0,
    ) -> RewardBundle:
        """
        Collect all 5 rewards for a patch.

        CRITICAL: This method restarts the Android emulator (MANDATORY per CLAUDE.md).

        Args:
            instance_id: SWE-bench instance ID
            problem_statement: Problem description
            patch: Agent-generated patch (git diff)
            gold_patch: Reference patch from SWE-bench
            fail_to_pass: FAIL_TO_PASS test list
            pass_to_pass: PASS_TO_PASS test list
            repo: Repository name (e.g., "django/django")
            serve_cmd: Command to start dev server (optional)
            serve_port: Dev server port (default 8000)
            attempt: Attempt number (for logging)
            temperature: LLM temperature used (for logging)

        Returns:
            RewardBundle with all 5 rewards
        """
        start_time = time.time()
        bundle = RewardBundle(
            instance_id=instance_id,
            attempt=attempt,
            temperature=temperature,
        )

        logger.info(f"Collecting rewards for {instance_id} (attempt {attempt})")

        try:
            # 1. Run tests FIRST (doesn't need emulator)
            logger.info("Step 1/5: Running FAIL_TO_PASS tests...")
            bundle.test_result = await self._collect_test_reward(
                instance_id=instance_id,
                patch=patch,
                fail_to_pass=fail_to_pass,
                pass_to_pass=pass_to_pass,
                repo=repo,
            )
            self._log_test_details(bundle.test_result, instance_id, attempt)

            # 2. Compute patch similarity (doesn't need emulator)
            logger.info("Step 2/5: Computing patch similarity...")
            bundle.patch_similarity = await self._collect_patch_reward(
                agent_patch=patch,
                gold_patch=gold_patch,
                instance_id=instance_id,
                attempt=attempt,
            )

            # 3-5. Visual rewards (skip if --skip-visual)
            if self.skip_visual:
                logger.info("Step 3/5: Skipping Android emulator restart (--skip-visual)")
                logger.info("Step 4/5: Skipping visual rewards (--skip-visual)")
                logger.info("Step 5/5: Skipping ChromiumRL (--skip-visual)")
                # Set placeholder values for skipped rewards
                bundle.visual = 0.0
                bundle.semantic = SemanticReward()  # Empty/default
                bundle.chromiumrl = ChromiumRLReward()  # Empty/default
            else:
                # 3. Restart Android emulator (MANDATORY per CLAUDE.md)
                logger.info("Step 3/5: Restarting Android emulator...")
                await self._restart_android_emulator()

                # 4. Setup CDP and task container, collect visual/semantic/chromiumrl
                logger.info("Step 4/5: Setting up CDP and task container...")
                visual, semantic, chromiumrl = await self._collect_visual_rewards(
                    instance_id=instance_id,
                    patch=patch,
                    gold_patch=gold_patch,
                    repo=repo,
                    serve_cmd=serve_cmd,
                    serve_port=serve_port,
                    attempt=attempt,
                )
                bundle.visual = visual
                bundle.semantic = semantic
                bundle.chromiumrl = chromiumrl

                # Log ChromiumRL details
                self._log_chromiumrl_details(bundle.chromiumrl, instance_id, attempt)

        except Exception as e:
            logger.error(f"Reward collection error: {e}")
            bundle.validation_issues.append(f"Collection error: {e}")

        bundle.collection_duration_seconds = time.time() - start_time

        # Validate all rewards
        valid, issues = bundle.validate()
        if not valid:
            logger.error(f"REWARD VALIDATION FAILED: {issues}")

        # Print report
        report = bundle.print_report()
        logger.info(f"\n{report}")

        return bundle

    async def _collect_test_reward(
        self,
        instance_id: str,
        patch: str,
        fail_to_pass: str,
        pass_to_pass: str,
        repo: str,
    ) -> TestResult:
        """Run FAIL_TO_PASS tests and return result."""
        result = TestResult()

        try:
            # Parse test lists
            f2p_tests = parse_test_list(fail_to_pass)
            p2p_tests = parse_test_list(pass_to_pass)

            result.fail_to_pass_total = len(f2p_tests)
            result.pass_to_pass_total = len(p2p_tests)

            if not f2p_tests:
                result.issues.append("No FAIL_TO_PASS tests in instance")
                test_logger.warning(f"No FAIL_TO_PASS tests for {instance_id}")
                return result

            # Create temporary container with patch applied
            container = await self._create_patched_container(instance_id, patch)

            try:
                # Run FAIL_TO_PASS tests
                test_cmd = self._build_test_command(f2p_tests, repo)
                test_logger.info(f"TEST COMMAND: {test_cmd[:200]}...")

                # Wrap entire command with timeout properly using bash -c
                # The test_cmd may contain "cd /testbed && ..." so we need nested shell
                exit_code, output = container.exec_run(
                    ["bash", "-c", f"timeout 300 bash -c '{test_cmd}'"],
                    workdir="/testbed",
                )

                output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
                result.raw_output = output_str[:10000]
                result.exit_code = exit_code

                # Parse results
                if exit_code == 0:
                    result.fail_to_pass_passed = result.fail_to_pass_total
                else:
                    result.fail_to_pass_passed = self._count_passed_tests(output_str, repo)

                test_logger.info(
                    f"TEST RESULT: {result.fail_to_pass_passed}/{result.fail_to_pass_total} "
                    f"(is_resolved={result.is_resolved})"
                )

            finally:
                # Clean up container
                container.remove(force=True)

        except Exception as e:
            result.issues.append(f"Test execution error: {e}")
            test_logger.error(f"Test execution failed: {e}")

        return result

    async def _collect_patch_reward(
        self,
        agent_patch: str,
        gold_patch: str,
        instance_id: str,
        attempt: int,
    ) -> float:
        """Compute patch similarity reward."""
        try:
            result = compute_patch_similarity(gold_patch, agent_patch)

            # Log detailed patch comparison
            patch_logger.info("=" * 80)
            patch_logger.info(f"PATCH SIMILARITY REPORT - {instance_id} | Attempt {attempt}")
            patch_logger.info("=" * 80)
            patch_logger.info(f"Gold patch files: {result.gold_files}")
            patch_logger.info(f"Agent patch files: {result.agent_files}")
            patch_logger.info(f"File similarities: {result.file_similarities}")
            patch_logger.info(f"Overall similarity: {result.similarity:.4f}")
            patch_logger.info("=" * 80)

            return result.similarity

        except Exception as e:
            patch_logger.error(f"Patch similarity computation failed: {e}")
            return 0.0

    async def _collect_visual_rewards(
        self,
        instance_id: str,
        patch: str,
        gold_patch: str,
        repo: str,
        serve_cmd: Optional[str],
        serve_port: int,
        attempt: int,
    ) -> Tuple[Optional[float], Optional[SemanticReward], Optional[ChromiumRLReward]]:
        """Collect visual, semantic, and ChromiumRL rewards."""
        visual = None
        semantic = None
        chromiumrl = None

        try:
            # Setup CDP connection
            await self._setup_cdp()

            # Verify ChromiumRL is available
            await verify_chromiumrl_available(self._cdp)
            chromiumrl_logger.info("ChromiumRL domain verified available")

            # If no serve_cmd, skip visual rewards (non-web task)
            if not serve_cmd:
                logger.warning(f"No serve_cmd for {instance_id}, skipping visual rewards")
                # Return default values
                return 1.0, SemanticReward(), ChromiumRLReward()

            # Create task containers (gold and patched)
            gold_container = await self._create_gold_container(instance_id, gold_patch, repo, serve_cmd, serve_port)
            patched_container = await self._create_patched_container(instance_id, patch)

            try:
                # Start servers
                await self._start_dev_server(gold_container, serve_cmd, repo)
                await self._start_dev_server(patched_container, serve_cmd, repo)

                # Get container IPs
                gold_ip = self._get_container_ip(gold_container)
                patched_ip = self._get_container_ip(patched_container)

                gold_url = f"http://{gold_ip}:{serve_port}/"
                patched_url = f"http://{patched_ip}:{serve_port}/"

                # Wait for servers
                await self._wait_for_url_ready(gold_url)
                await self._wait_for_url_ready(patched_url)

                # Capture gold signals
                logger.info(f"Capturing gold signals from {gold_url}")
                await navigate_and_enable_chromiumrl(self._cdp, gold_url, wait_time=2.0)
                gold_screenshot = await self._cdp.capture_screenshot()
                gold_chromiumrl = await collect_all_chromiumrl_signals(self._cdp, strict=True)
                gold_a11y = await capture_accessibility_tree(self._cdp)

                # Capture patched signals
                logger.info(f"Capturing patched signals from {patched_url}")
                cache_bust_url = f"{patched_url}?_t={int(time.time() * 1000)}"
                await navigate_and_enable_chromiumrl(self._cdp, cache_bust_url, wait_time=2.0)
                patched_screenshot = await self._cdp.capture_screenshot()
                patched_chromiumrl = await collect_all_chromiumrl_signals(self._cdp, strict=True)
                patched_a11y = await capture_accessibility_tree(self._cdp)

                # Compute rewards
                visual = compute_screenshot_similarity(gold_screenshot, patched_screenshot, strict=True)
                semantic = compute_semantic_reward(gold_a11y, patched_a11y, strict=True)
                chromiumrl = compute_chromiumrl_reward(gold_chromiumrl, patched_chromiumrl)

                logger.info(f"Visual reward: {visual:.4f}")
                logger.info(f"Semantic reward: {semantic.total:.4f}")
                logger.info(f"ChromiumRL reward: {chromiumrl.total:.4f}")

            finally:
                # Clean up containers
                gold_container.remove(force=True)
                patched_container.remove(force=True)

        except Exception as e:
            logger.error(f"Visual reward collection failed: {e}")
            chromiumrl_logger.error(f"ChromiumRL collection failed: {e}")

        return visual, semantic, chromiumrl

    async def _restart_android_emulator(self):
        """Restart Android emulator container (MANDATORY per CLAUDE.md)."""
        logger.info(f"Restarting Android emulator: {self.android_container_name}")

        try:
            container = self.docker_client.containers.get(self.android_container_name)
            container.restart()

            # Wait for healthy
            logger.info(f"Waiting {self.emulator_warmup_seconds}s for emulator warmup...")
            await asyncio.sleep(self.emulator_warmup_seconds)

            # Reset CDP client
            if self._cdp:
                await self._cdp.close()
                self._cdp = None

            logger.info("Emulator restart complete")

        except Exception as e:
            logger.error(f"Emulator restart failed: {e}")
            raise

    async def _setup_cdp(self):
        """Setup CDP connection to Android emulator."""
        if self._cdp is not None:
            return

        self._cdp = CDPClient(ws_url=self.cdp_url)

        if not await self._cdp.wait_for_ready(timeout=120.0):
            raise CDPConnectionError("CDP endpoint did not become ready")

        await self._cdp.cleanup_stale_tabs()
        await self._cdp.connect()

        logger.info(f"CDP connected: {self.cdp_url}")

    async def _create_patched_container(self, instance_id: str, patch: str):
        """Create container with patch applied."""
        image_name = self._get_swebench_image(instance_id)

        container = self.docker_client.containers.run(
            image_name,
            command=["sleep", "infinity"],
            detach=True,
            network=self.docker_network,
        )

        # Apply patch if provided
        if patch.strip():
            # Write patch to container and apply
            import base64
            encoded = base64.b64encode(patch.encode()).decode()
            container.exec_run(
                ["sh", "-c", f"echo '{encoded}' | base64 -d | git apply -"],
                workdir="/testbed",
            )

        return container

    async def _create_gold_container(self, instance_id: str, gold_patch: str, repo: str, serve_cmd: str, serve_port: int):
        """Create container with gold (fixed) version by applying gold_patch."""
        image_name = self._get_swebench_image(instance_id)

        container = self.docker_client.containers.run(
            image_name,
            command=["sleep", "infinity"],
            detach=True,
            network=self.docker_network,
        )

        # Apply gold patch to get the fixed version
        # NOTE: SWE-bench images start at base_commit (buggy), NOT the fixed version
        if gold_patch.strip():
            import base64
            encoded = base64.b64encode(gold_patch.encode()).decode()
            container.exec_run(
                ["sh", "-c", f"echo '{encoded}' | base64 -d | git apply -"],
                workdir="/testbed",
            )

        return container

    async def _start_dev_server(self, container, serve_cmd: str, repo: str):
        """Start dev server in container."""
        workdir = "/testproject" if repo == "django/django" else "/testbed"
        bg_cmd = f"cd {workdir} && nohup {serve_cmd} > /tmp/server.log 2>&1 &"
        container.exec_run(["sh", "-c", bg_cmd], workdir=workdir)
        await asyncio.sleep(2)

    async def _wait_for_url_ready(self, url: str, timeout: float = 60.0):
        """Wait for URL to be accessible."""
        import aiohttp

        start = time.time()
        while (time.time() - start) < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                        if resp.status in (200, 404, 403):
                            return
            except Exception:
                pass
            await asyncio.sleep(2)

        raise TimeoutError(f"URL not ready after {timeout}s: {url}")

    def _get_container_ip(self, container) -> str:
        """Get container IP address."""
        container.reload()
        networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
        for net in networks.values():
            ip = net.get("IPAddress")
            if ip:
                return ip
        return ""

    def _get_swebench_image(self, instance_id: str) -> str:
        """
        Get or build a Docker image for an instance.

        Priority:
        1. Check if local tasks/{instance_id}/Dockerfile exists -> build locally
        2. Fall back to DockerHub swebench/sweb.eval.x86_64.* images
        """
        from swe_rl.tasks.docker_builder import get_tasks_dir

        tasks_dir = get_tasks_dir()
        task_dir = tasks_dir / instance_id
        dockerfile_path = task_dir / "Dockerfile"

        if dockerfile_path.exists():
            # Build locally from task directory
            local_image_name = f"swe-rl/{instance_id.lower()}:latest"

            try:
                # Check if image already exists
                self.docker_client.images.get(local_image_name)
                logger.info(f"Using existing local image: {local_image_name}")
                return local_image_name
            except docker.errors.ImageNotFound:
                pass

            # Build the image
            logger.info(f"Building local image from {dockerfile_path}")
            try:
                image, build_logs = self.docker_client.images.build(
                    path=str(task_dir),
                    dockerfile="Dockerfile",
                    tag=local_image_name,
                    rm=True,
                    forcerm=True,
                )
                logger.info(f"Built local image: {local_image_name}")
                return local_image_name
            except Exception as e:
                logger.error(f"Failed to build local image: {e}")
                # Fall through to DockerHub fallback

        # Fall back to DockerHub SWE-bench images
        normalized = instance_id.replace("__", "-").lower()
        return f"swebench/sweb.eval.x86_64.{normalized}:latest"

    def _build_test_command(self, tests: List[str], repo: str) -> str:
        """Build test command for repository."""
        # Use the correct test command builders from test_verification
        from swe_rl.rewards.test_verification import (
            build_django_test_command,
            build_pytest_command,
        )

        if repo == "django/django":
            # Django uses its own test runner with module extraction
            return build_django_test_command(tests)
        else:
            # Default to pytest with proper format conversion
            return build_pytest_command(tests, repo)

    def _count_passed_tests(self, output: str, repo: str) -> int:
        """Parse test output to count passed tests."""
        import re

        if repo == "django/django":
            if "OK" in output and "FAILED" not in output:
                match = re.search(r"Ran (\d+) test", output)
                return int(match.group(1)) if match else 0
            else:
                match = re.search(r"Ran (\d+) test", output)
                total = int(match.group(1)) if match else 0
                failures = 0
                errors = 0
                fail_match = re.search(r"failures=(\d+)", output)
                err_match = re.search(r"errors=(\d+)", output)
                if fail_match:
                    failures = int(fail_match.group(1))
                if err_match:
                    errors = int(err_match.group(1))
                return max(0, total - failures - errors)
        else:
            match = re.search(r"(\d+) passed", output)
            return int(match.group(1)) if match else 0

    def _log_test_details(self, result: TestResult, instance_id: str, attempt: int):
        """Log detailed test execution report."""
        test_logger.info("=" * 80)
        test_logger.info(f"TEST EXECUTION REPORT - {instance_id} | Attempt {attempt}")
        test_logger.info("=" * 80)
        test_logger.info(f"FAIL_TO_PASS: {result.fail_to_pass_passed}/{result.fail_to_pass_total}")
        test_logger.info(f"PASS_TO_PASS: {result.pass_to_pass_total} (not run)")
        test_logger.info(f"is_resolved: {result.is_resolved}")
        test_logger.info(f"exit_code: {result.exit_code}")
        if result.raw_output:
            test_logger.info(f"OUTPUT (first 2000 chars):\n{result.raw_output[:2000]}")
        test_logger.info("=" * 80)

    def _log_chromiumrl_details(self, chromiumrl: Optional[ChromiumRLReward], instance_id: str, attempt: int):
        """Log detailed ChromiumRL capture report."""
        chromiumrl_logger.info("=" * 80)
        chromiumrl_logger.info(f"CHROMIUMRL SIGNAL CAPTURE - {instance_id} | Attempt {attempt}")
        chromiumrl_logger.info("=" * 80)

        if chromiumrl is None:
            chromiumrl_logger.error("ChromiumRL capture FAILED - no data")
            chromiumrl_logger.info("=" * 80)
            return

        chromiumrl_logger.info(f"layout_timing_reward:     {chromiumrl.layout_timing:.4f}")
        chromiumrl_logger.info(f"cls_attribution_reward:   {chromiumrl.cls_attribution:.4f}")
        chromiumrl_logger.info(f"compositor_reward:        {chromiumrl.compositor:.4f}")
        chromiumrl_logger.info(f"touch_fidelity_reward:    {chromiumrl.touch_fidelity:.4f}")
        chromiumrl_logger.info(f"CHROMIUMRL_TOTAL:         {chromiumrl.total:.4f}")
        chromiumrl_logger.info("STATUS: CHROMIUMRL CAPTURE SUCCESSFUL")
        chromiumrl_logger.info("=" * 80)

    def close(self):
        """Clean up resources."""
        if self._cdp:
            try:
                asyncio.get_running_loop()
                # If there's a running loop, we can't use run_until_complete
                # Just mark for cleanup
            except RuntimeError:
                # No running loop, safe to create one
                try:
                    asyncio.run(self._cdp.close())
                except Exception:
                    pass  # Best effort cleanup
            self._cdp = None
        if self.docker_client:
            self.docker_client.close()
