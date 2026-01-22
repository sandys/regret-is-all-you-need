"""
SWE-bench Visual Environment.

The main RL environment for code-fixing with visual rewards.
"""

import asyncio
import logging
import time
from typing import Any, Dict, Optional, Tuple

import aiohttp
import docker

from ..browser.cdp_client import CDPClient, CDPConnectionError
from ..config import Config
from ..rewards.chromiumrl import (
    verify_chromiumrl_available,
    enable_chromiumrl_tracing,
    navigate_and_enable_chromiumrl,
    collect_all_chromiumrl_signals,
    compute_chromiumrl_reward,
)
from ..rewards.composite import composite_reward, compute_multi_signal_reward
from ..rewards.patch_similarity import compute_patch_similarity, PatchSimilarityReward
from ..rewards.test_verification import (
    run_verification_tests,
    TestResult,
    build_django_test_command,
    parse_test_list,
)
from ..rewards.semantic_reward import (
    capture_accessibility_tree,
    compute_semantic_reward,
    SemanticReward,
)
from ..rewards.visual import compute_screenshot_similarity
from ..tasks.docker_builder import TaskImageBuilder
from ..tasks.task import Task
from ..utils.docker_labels import get_task_container_labels

logger = logging.getLogger(__name__)


class SWEBenchVisualEnv:
    """
    RL Environment for visual bug fixing.

    Combines:
    - SWE-bench tasks (real bugs from GitHub)
    - Docker sandbox (isolated task execution)
    - Android emulator (visual rewards via CDP)

    The environment follows the OpenAI Gym-style interface:
    - reset(): Initialize a new task
    - step(): Execute an action and get observation, reward, done
    - close(): Cleanup resources
    """

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the environment.

        Args:
            config: Configuration object (uses defaults if not provided)
        """
        self.config = config or Config()

        # Docker client for managing containers
        self.docker_client = docker.from_env()

        # CDP client for browser automation
        self.cdp: Optional[CDPClient] = None

        # Task image builder
        self.image_builder = TaskImageBuilder(
            docker_client=self.docker_client,
            image_prefix=self.config.docker.image_prefix,
            network=self.config.docker.network,
        )

        # Current state
        self.current_task: Optional[Task] = None
        self.task_container: Optional[docker.models.containers.Container] = None
        self.gold_screenshot: Optional[str] = None
        self.step_count: int = 0
        self._started: bool = False

        # ChromiumRL signal storage for reward computation
        self.gold_chromiumrl_signals: Optional[Dict[str, Any]] = None
        self.current_chromiumrl_signals: Optional[Dict[str, Any]] = None

        # Accessibility tree storage for semantic reward computation
        self.gold_accessibility_tree: Optional[list] = None
        self.current_accessibility_tree: Optional[list] = None

        # Patch similarity storage (Meta SWE-RL)
        self.gold_patch: Optional[str] = None

    async def reset(
        self,
        task: Task,
        gold_screenshot: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Reset the environment for a new task.

        Args:
            task: Task to solve
            gold_screenshot: Pre-captured gold screenshot (optional)

        Returns:
            Initial observation dictionary
        """
        # Cleanup any previous task
        await self._cleanup_task()

        # Reset browser state between tasks to prevent accumulation
        await self._reset_browser_state()

        self.current_task = task
        self.step_count = 0
        self._started = True
        self.gold_patch = task.patch  # Store gold patch for similarity computation

        logger.info(f"Resetting environment for task: {task.instance_id}")

        # 1. Build or get task image
        image_name = self.image_builder.get_image_name(task)
        if not self.image_builder.image_exists(task):
            logger.info(f"Building image for task {task.instance_id}")
            self.image_builder.build_image(task)

        # 2. Start task container
        # IMPORTANT: Override CMD to keep container alive for exec commands
        # The Dockerfile CMD runs the dev server, but if it crashes the container exits
        # Instead, we keep the container alive with 'sleep infinity' and start server separately
        container_name = f"task_{task.short_id}_{int(time.time())}"
        logger.info(f"Starting task container: {container_name}")

        self.task_container = self.docker_client.containers.run(
            image_name,
            name=container_name,
            detach=True,
            network=self.config.docker.network,
            labels=get_task_container_labels("buggy"),
            command=["sleep", "infinity"],  # Keep container alive
            working_dir="/testbed",  # Set working directory for agent commands
        )

        # Wait for container to be running
        await self._wait_for_container_ready()

        # 3. Start the dev server in the background
        await self._start_dev_server()

        # 4. Wait for dev server to be ready
        await self._wait_for_server_ready()

        # 5. Setup CDP connection (reuse if already connected)
        if self.cdp is None:
            await self._setup_cdp()

        # 6. Get or capture gold screenshot
        if gold_screenshot:
            self.gold_screenshot = gold_screenshot
        else:
            # Need to capture gold from fixed version
            self.gold_screenshot = await self._capture_gold_screenshot(task)

        # 7. Navigate to task URL using WARMUP pattern
        # This is a DIFFERENT origin than gold, so we need to re-enable ChromiumRL
        task_url = self._get_task_url()
        cache_bust_url = f"{task_url}?_t={int(time.time() * 1000)}"
        await navigate_and_enable_chromiumrl(
            self.cdp,
            cache_bust_url,
            wait_time=self.config.environment.wait_after_action,
        )
        logger.info("ChromiumRL enabled on buggy task renderer")

        # 8. Capture initial observation
        observation = await self._capture_observation()
        observation["problem_statement"] = task.problem_statement
        observation["task_url"] = task_url

        return observation

    async def step(
        self,
        action: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute an action and return the result.

        Args:
            action: Action dictionary with:
                - type: Action type ("edit", "exec", "navigate", "submit")
                - Other action-specific fields

        Returns:
            Tuple of (observation, reward, done, info)
        """
        if not self._started or self.task_container is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        self.step_count += 1
        action_type = action.get("type", "")

        logger.info(f"Step {self.step_count}: {action_type}")

        info: Dict[str, Any] = {
            "action": action,
            "step": self.step_count,
        }

        # Store action results to merge into observation later
        action_result: Dict[str, Any] = {}

        try:
            # Execute the action
            if action_type == "edit":
                await self._execute_edit(action)
                action_result["success"] = True
                action_result["message"] = f"Updated {action.get('path', 'file')}"
            elif action_type == "exec":
                result = await self._execute_command(action)
                info["exec_result"] = result
                action_result["exec_result"] = result
                action_result["exit_code"] = 0 if result else 1
            elif action_type == "search":
                # Search for files/code in the container
                query = action.get("query", "")
                path = action.get("path", ".")
                result = await self._execute_search(query, path)
                action_result["search_results"] = result
                info["search_results"] = result
            elif action_type == "read":
                # Read a file from the container
                path = action.get("path", "")
                content = await self._execute_read(path)
                action_result["file_content"] = content
                action_result["path"] = path
                info["file_content"] = content
            elif action_type == "navigate":
                url = action.get("url", self._get_task_url())
                await self.cdp.navigate(url)
            elif action_type == "submit":
                # Final submission - run verification tests (FAIL_TO_PASS)
                verification_result = await self._run_verification_tests()
                info["verification"] = {
                    "fail_to_pass_passed": verification_result.fail_to_pass_passed,
                    "fail_to_pass_total": verification_result.fail_to_pass_total,
                    "pass_rate": verification_result.fail_to_pass_rate,
                    "is_resolved": verification_result.is_resolved,
                    "issues": verification_result.issues,
                }
                info["tests_passed"] = verification_result.is_resolved
                action_result["submitted"] = True
                action_result["verification"] = info["verification"]
                logger.info(f"Verification: {verification_result.fail_to_pass_passed}/{verification_result.fail_to_pass_total} tests pass (resolved={verification_result.is_resolved})")
            else:
                logger.warning(f"Unknown action type: {action_type}")
                action_result["error"] = f"Unknown action type: {action_type}"

            # Wait for changes to take effect
            await asyncio.sleep(self.config.environment.wait_after_action)

            # Navigate with cache-busting if code was modified
            if action_type in ("edit", "exec"):
                # Use timestamp-based cache busting to ensure fresh content
                cache_bust_url = f"{self._get_task_url()}?_t={int(time.time() * 1000)}"
                await self.cdp.navigate(
                    cache_bust_url, wait_time=self.config.environment.wait_after_action
                )

        except Exception as e:
            logger.error(f"Action execution failed: {e}")
            info["error"] = str(e)

        # Capture observation
        observation = await self._capture_observation()

        # Merge action results into observation
        observation.update(action_result)

        # Compute rewards
        test_reward = 0.0
        visual_reward = 0.0
        chromiumrl_reward = None

        if self.config.environment.capture_screenshots:
            current_screenshot = observation.get("screenshot", "")
            # NOTE: strict=True - will raise exception if computation fails
            visual_reward = compute_screenshot_similarity(
                self.gold_screenshot,
                current_screenshot,
                strict=True,  # FAIL FAST if visual reward computation fails
            )
            info["visual_reward"] = visual_reward
            logger.info(f"[Reward] Visual reward (SSIM): {visual_reward:.4f}")

            # Compute ChromiumRL reward comparing gold vs current signals
            # NOTE: ChromiumRL signals are collected with strict=True during reset()
            if self.gold_chromiumrl_signals and self.current_chromiumrl_signals:
                chromiumrl_reward = compute_chromiumrl_reward(
                    before_signals=self.gold_chromiumrl_signals,
                    after_signals=self.current_chromiumrl_signals,
                )
                info["chromiumrl_reward"] = {
                    "layout_timing": chromiumrl_reward.layout_timing,
                    "cls_attribution": chromiumrl_reward.cls_attribution,
                    "compositor": chromiumrl_reward.compositor,
                    "touch_fidelity": chromiumrl_reward.touch_fidelity,
                    "total": chromiumrl_reward.total,
                }
                logger.info(
                    f"[Reward] ChromiumRL reward: total={chromiumrl_reward.total:.4f} "
                    f"(layout={chromiumrl_reward.layout_timing:.2f}, cls={chromiumrl_reward.cls_attribution:.2f}, "
                    f"compositor={chromiumrl_reward.compositor:.2f}, touch={chromiumrl_reward.touch_fidelity:.2f})"
                )
            else:
                # Log warning about missing ChromiumRL signals
                if not self.gold_chromiumrl_signals:
                    logger.warning("[Reward] WARNING: gold_chromiumrl_signals is None - ChromiumRL reward skipped")
                if not self.current_chromiumrl_signals:
                    logger.warning("[Reward] WARNING: current_chromiumrl_signals is None - ChromiumRL reward skipped")

        # Run tests for test reward (optionally on every step)
        if action_type == "submit" or self.step_count % 5 == 0:
            test_reward = await self._compute_test_reward()
            info["test_reward"] = test_reward

        # Compute semantic reward from accessibility tree comparison
        # NOTE: strict=True - will raise exception if computation fails
        semantic_reward: Optional[SemanticReward] = None
        if self.gold_accessibility_tree and self.current_accessibility_tree:
            semantic_reward = compute_semantic_reward(
                gold_nodes=self.gold_accessibility_tree,
                current_nodes=self.current_accessibility_tree,
                strict=True,  # FAIL FAST if semantic reward computation fails
            )
            info["semantic_reward"] = {
                "role_distribution": semantic_reward.role_distribution,
                "text_content": semantic_reward.text_content,
                "interactive_elements": semantic_reward.interactive_elements,
                "landmarks": semantic_reward.landmark_coverage,
                "hierarchical": semantic_reward.hierarchical_structure,
                "form_state": semantic_reward.form_state,
                "total": semantic_reward.total,
            }
            logger.info(f"[Reward] Semantic reward: {semantic_reward.total:.4f}")
        else:
            # Log warning but don't fail - some pages may not have accessibility trees
            if not self.gold_accessibility_tree:
                logger.warning("[Reward] WARNING: gold_accessibility_tree is None - semantic reward skipped")
            if not self.current_accessibility_tree:
                logger.warning("[Reward] WARNING: current_accessibility_tree is None - semantic reward skipped")

        # Compute patch similarity reward (Meta SWE-RL)
        patch_reward: Optional[PatchSimilarityReward] = None
        if self.gold_patch:
            try:
                agent_diff = self._get_agent_diff()
                patch_reward = compute_patch_similarity(self.gold_patch, agent_diff)
                info["patch_reward"] = {
                    "similarity": patch_reward.similarity,
                    "file_similarities": patch_reward.file_similarities,
                    "gold_files": patch_reward.gold_files,
                    "agent_files": patch_reward.agent_files,
                    "issues": patch_reward.issues,
                }
                logger.debug(f"Patch reward: {patch_reward.similarity:.4f}")
            except Exception as e:
                logger.warning(f"Failed to compute patch similarity: {e}")
                patch_reward = None

        # Compute reward using multi-signal system when ChromiumRL is available
        if chromiumrl_reward:
            multi_reward = compute_multi_signal_reward(
                visual=visual_reward,
                # Semantic signals (from accessibility tree comparison)
                semantic_role_distribution=semantic_reward.role_distribution if semantic_reward else 0.0,
                semantic_text_content=semantic_reward.text_content if semantic_reward else 0.0,
                semantic_interactive=semantic_reward.interactive_elements if semantic_reward else 0.0,
                semantic_landmarks=semantic_reward.landmark_coverage if semantic_reward else 0.0,
                semantic_hierarchical=semantic_reward.hierarchical_structure if semantic_reward else 0.0,
                semantic_form_state=semantic_reward.form_state if semantic_reward else 0.0,
                # ChromiumRL signals
                chromiumrl_layout=chromiumrl_reward.layout_timing,
                chromiumrl_cls=chromiumrl_reward.cls_attribution,
                chromiumrl_compositor=chromiumrl_reward.compositor,
                chromiumrl_touch=chromiumrl_reward.touch_fidelity,
                # Patch similarity (Meta SWE-RL)
                patch_similarity=patch_reward.similarity if patch_reward else 0.0,
            )
            reward = multi_reward.total
            info["multi_signal_reward"] = multi_reward.to_dict()
            logger.debug(f"Multi-signal reward: {reward:.4f} (visual={visual_reward:.4f}, "
                        f"semantic={multi_reward.semantic_total:.4f}, "
                        f"chromiumrl={chromiumrl_reward.total:.4f}, "
                        f"patch={multi_reward.patch_similarity:.4f})")
        else:
            # Fallback to legacy composite reward (should not happen with WootzApp)
            reward = composite_reward(
                test_reward=test_reward,
                visual_reward=visual_reward,
                test_weight=self.config.reward.test_weight,
                mode=self.config.reward.mode,
            )

        # Check termination
        done = False
        if action_type == "submit":
            done = True
        elif self.step_count >= self.config.environment.max_steps:
            done = True
            info["terminated"] = "max_steps"
        elif reward >= self.config.reward.success_threshold:
            done = True
            info["terminated"] = "success"

        info["tests_passed"] = test_reward > 0.9

        return observation, reward, done, info

    async def _capture_observation(self) -> Dict[str, Any]:
        """Capture current observation from the environment."""
        observation = {}

        if self.config.environment.capture_screenshots and self.cdp:
            try:
                observation["screenshot"] = await self.cdp.capture_screenshot()

                # Collect current ChromiumRL signals for reward computation
                # NOTE: strict=True - will raise exception if signal collection fails
                self.current_chromiumrl_signals = await collect_all_chromiumrl_signals(
                    self.cdp,
                    strict=True,  # FAIL FAST if ChromiumRL signal collection fails
                )

                # Log signal capture for debugging
                if self.current_chromiumrl_signals:
                    layers = len(self.current_chromiumrl_signals.get('compositor_layers', []))
                    elements = len(self.current_chromiumrl_signals.get('layout_elements', []))
                    gpu = self.current_chromiumrl_signals.get('total_gpu_memory', 0) / 1024
                    logger.info(f"[Observation] ChromiumRL signals: layers={layers}, elements={elements}, GPU={gpu:.1f}KB")

                # Collect current accessibility tree for semantic reward computation
                # NOTE: Let exceptions propagate - semantic reward needs valid accessibility tree
                self.current_accessibility_tree = await capture_accessibility_tree(self.cdp)
                if self.current_accessibility_tree:
                    logger.info(f"[Observation] Captured accessibility tree: {len(self.current_accessibility_tree)} nodes")
                else:
                    logger.warning("[Observation] Accessibility tree capture returned None/empty")
            except Exception as e:
                # Re-raise critical errors - don't silently fail on reward computation errors
                logger.error(f"[Observation] CRITICAL: Failed to capture screenshot/signals: {e}")
                raise  # FAIL FAST - don't silently return empty data

        return observation

    async def _execute_edit(self, action: Dict[str, Any]):
        """Execute a file edit action."""
        path = action.get("path")
        content = action.get("content")

        if not path or content is None:
            raise ValueError("Edit action requires 'path' and 'content'")

        # Use base64 encoding to safely transfer content without shell escaping issues
        import base64
        encoded = base64.b64encode(content.encode()).decode()
        cmd = f"echo '{encoded}' | base64 -d > {path}"

        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", cmd],
            workdir="/testbed",
        )

        if exit_code != 0:
            logger.warning(f"Edit failed (exit {exit_code}): {output}")

    async def _execute_command(self, action: Dict[str, Any]) -> str:
        """Execute a shell command in the container with timeout."""
        command = action.get("command", "")
        timeout_secs = self.config.environment.exec_timeout_seconds

        # Wrap command with timeout to prevent hanging
        timed_command = f"timeout {timeout_secs}s sh -c {repr(command)}"

        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", timed_command],
            workdir="/testbed",
        )

        output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)

        # Exit code 124 means timeout was reached
        if exit_code == 124:
            logger.warning(f"Command timed out after {timeout_secs}s: {command[:100]}")
            output_str = f"[TIMEOUT after {timeout_secs}s]\n{output_str}"
        else:
            logger.debug(f"Command '{command}' exited with {exit_code}")

        return output_str

    async def _execute_search(self, query: str, path: str = ".") -> list:
        """Search for files or code patterns in the container."""
        # Use grep for code search, find for file search
        if "*" in query or "/" in query:
            # File pattern search
            cmd = f"find {path} -name '{query}' -type f 2>/dev/null | head -50"
        else:
            # Code search with grep
            cmd = f"grep -rl '{query}' {path} 2>/dev/null | head -50"

        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", cmd],
            workdir="/testbed",
        )

        output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
        results = [f.strip() for f in output_str.strip().split("\n") if f.strip()]
        logger.info(f"Search '{query}' found {len(results)} results")
        return results

    async def _execute_read(self, path: str) -> str:
        """Read a file from the container."""
        exit_code, output = self.task_container.exec_run(
            ["cat", path],
            workdir="/testbed",
        )

        if exit_code != 0:
            return f"Error: Could not read file {path}"

        output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
        # Truncate very large files
        if len(output_str) > 50000:
            output_str = output_str[:50000] + "\n... [truncated]"
        logger.info(f"Read {len(output_str)} chars from {path}")
        return output_str

    async def _run_tests(self) -> bool:
        """Run tests and return whether they passed."""
        if not self.current_task:
            return False

        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", self.current_task.test_cmd],
            workdir="/testbed",
        )

        return exit_code == 0

    async def _run_verification_tests(self) -> TestResult:
        """
        Run SWE-bench verification tests (FAIL_TO_PASS).

        This is the core evaluation for SWE-bench Verified:
        - FAIL_TO_PASS tests should fail before fix and pass after
        - If ALL FAIL_TO_PASS tests pass, the task is resolved

        Returns:
            TestResult with pass rates and details
        """
        result = TestResult()

        if not self.current_task or not self.task_container:
            result.issues.append("No task or container")
            return result

        # Parse test lists from task
        fail_to_pass = parse_test_list(self.current_task.fail_to_pass)
        pass_to_pass = parse_test_list(self.current_task.pass_to_pass)

        result.fail_to_pass_total = len(fail_to_pass)
        result.pass_to_pass_total = len(pass_to_pass)

        if not fail_to_pass:
            result.issues.append("No FAIL_TO_PASS tests in task")
            logger.warning(f"Task {self.current_task.instance_id} has no FAIL_TO_PASS tests")
            return result

        logger.info(f"Running {len(fail_to_pass)} verification tests...")

        # Build test command based on repo
        repo = self.current_task.repo
        if repo == "django/django":
            test_cmd = build_django_test_command(fail_to_pass)
        else:
            # Generic pytest command
            test_args = " ".join(fail_to_pass)
            test_cmd = f"python -m pytest {test_args} -v --tb=short 2>&1"

        # Build the full command - test_cmd already has `cd /testbed &&` for Django
        if repo == "django/django":
            # Django test_cmd already has cd - just add timeout
            full_cmd = f"timeout 300 {test_cmd.replace('cd /testbed && ', '')}"
        else:
            full_cmd = f"timeout 300 {test_cmd}"

        logger.info(f"Verification test command: {full_cmd[:200]}...")

        # Run tests with timeout
        try:
            exit_code, output = self.task_container.exec_run(
                ["sh", "-c", full_cmd],
                workdir="/testbed",
            )

            result.exit_code = exit_code
            output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
            result.raw_output = output_str[:10000]  # Truncate for logging

            # Log first/last few lines of output for debugging
            output_lines = output_str.strip().split('\n')
            if output_lines:
                logger.debug(f"Test output (first 3 lines): {output_lines[:3]}")
                logger.debug(f"Test output (last 3 lines): {output_lines[-3:]}")
            logger.debug(f"Test exit code: {exit_code}")

            # Count actual tests run (Django runs whole modules, may be more than 439)
            actual_tests_run = self._count_total_tests(output_str, repo)
            if actual_tests_run > result.fail_to_pass_total:
                # Update total to reflect actual tests run by modules
                logger.debug(f"Modules ran {actual_tests_run} tests (metadata had {result.fail_to_pass_total} test methods)")
                result.fail_to_pass_total = actual_tests_run

            if exit_code == 0:
                # All tests passed!
                result.fail_to_pass_passed = actual_tests_run
                logger.info(f"✓ ALL {actual_tests_run} tests pass!")
            else:
                # Parse output to count passed tests
                result.fail_to_pass_passed = self._count_passed_tests(output_str, repo)
                logger.info(f"FAIL_TO_PASS: {result.fail_to_pass_passed}/{actual_tests_run} tests pass")

        except Exception as e:
            result.issues.append(f"Test execution error: {str(e)}")
            logger.error(f"Verification test execution failed: {e}")

        return result

    def _count_total_tests(self, output: str, repo: str) -> int:
        """Parse test output to count total tests run."""
        import re

        # Django: "Ran X tests in Y.YYYs"
        match = re.search(r"Ran (\d+) test", output)
        return int(match.group(1)) if match else 0

    def _count_passed_tests(self, output: str, repo: str) -> int:
        """Parse test output to count passed tests."""
        import re

        if repo == "django/django":
            # Django format: "Ran X tests" + "OK" or "FAILED (failures=N)"
            if "OK" in output and "FAILED" not in output:
                match = re.search(r"Ran (\d+) test", output)
                return int(match.group(1)) if match else 0
            else:
                # Some tests failed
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
            # Pytest format
            match = re.search(r"(\d+) passed", output)
            return int(match.group(1)) if match else 0

    async def _compute_test_reward(self) -> float:
        """Compute test-based reward (0.0 to 1.0) using verification tests."""
        # Use verification tests (FAIL_TO_PASS) for accurate reward
        result = await self._run_verification_tests()

        if result.fail_to_pass_total == 0:
            # No verification tests available - fall back to generic tests
            passed = await self._run_tests()
            return 1.0 if passed else 0.0

        # Return the pass rate of FAIL_TO_PASS tests
        return result.fail_to_pass_rate

    def _get_agent_diff(self) -> str:
        """Get git diff from task container showing agent's code changes."""
        if not self.task_container:
            return ""

        try:
            exit_code, output = self.task_container.exec_run(
                ["git", "diff"],
                workdir="/testbed",
            )

            if exit_code != 0:
                logger.warning(f"git diff failed with exit code {exit_code}")
                return ""

            diff_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
            return diff_str
        except Exception as e:
            logger.warning(f"Failed to get agent diff: {e}")
            return ""

    async def _capture_gold_screenshot(self, task: Task) -> str:
        """
        Capture gold screenshot from the fixed version.

        This involves:
        1. Building the gold image (with fix applied)
        2. Starting a temporary gold container
        3. Navigating and capturing screenshot
        4. Cleaning up
        """
        logger.info("Capturing gold screenshot...")

        # Build gold image
        gold_image = self.image_builder.build_gold_image(task)

        # Start temporary gold container
        # Use sleep infinity to keep container alive, start server in background
        gold_container = self.docker_client.containers.run(
            gold_image,
            name=f"gold_{task.short_id}_{int(time.time())}",
            detach=True,
            network=self.config.docker.network,
            labels=get_task_container_labels("gold"),
            command=["sleep", "infinity"],  # Keep container alive
        )

        try:
            # Start dev server in background
            serve_cmd = task.serve_cmd
            if serve_cmd:
                workdir = "/testproject" if task.repo == "django/django" else "/testbed"
                bg_cmd = f"cd {workdir} && nohup {serve_cmd} > /tmp/server.log 2>&1 &"
                gold_container.exec_run(["sh", "-c", bg_cmd], workdir=workdir)
                await asyncio.sleep(2)  # Give server time to start

            # Get container IP for Android Chrome access
            gold_ip = self._get_container_ip(gold_container)
            if not gold_ip:
                raise RuntimeError(f"Could not get IP for gold container: {gold_container.name}")

            # Wait for server to be ready
            gold_url = f"http://{gold_ip}:{task.serve_port}/"
            await self._wait_for_url_ready(gold_url)

            # Use WARMUP pattern: Navigate → Enable ChromiumRL → Reload
            # This ensures ChromiumRL hooks are installed on the correct renderer
            cache_bust_url = f"{gold_url}?_t={int(time.time() * 1000)}"
            await navigate_and_enable_chromiumrl(
                self.cdp,
                cache_bust_url,
                wait_time=self.config.environment.wait_after_action,
            )
            gold_screenshot = await self.cdp.capture_screenshot()

            # Collect gold ChromiumRL signals for reward comparison
            # NOTE: strict=True - will raise exception if signal collection fails
            self.gold_chromiumrl_signals = await collect_all_chromiumrl_signals(
                self.cdp,
                strict=True,  # FAIL FAST if ChromiumRL signal collection fails
            )
            logger.info(f"Collected gold ChromiumRL signals: CLS={self.gold_chromiumrl_signals.get('total_cls', 0):.4f}, "
                       f"GPU={self.gold_chromiumrl_signals.get('total_gpu_memory', 0) / 1024:.1f}KB, "
                       f"Layers={len(self.gold_chromiumrl_signals.get('compositor_layers', []))}, "
                       f"Elements={len(self.gold_chromiumrl_signals.get('layout_elements', []))}")

            # Collect gold accessibility tree for semantic reward comparison
            # NOTE: Let exceptions propagate - semantic reward needs valid accessibility tree
            self.gold_accessibility_tree = await capture_accessibility_tree(self.cdp)
            if self.gold_accessibility_tree:
                logger.info(f"Collected gold accessibility tree: {len(self.gold_accessibility_tree)} nodes")
            else:
                logger.warning("[Accessibility] Gold accessibility tree capture returned None/empty - semantic reward will be skipped")

            return gold_screenshot

        finally:
            # Cleanup gold container
            try:
                gold_container.remove(force=True)
            except Exception:
                pass

    async def _setup_cdp(self):
        """Setup CDP connection to the Android emulator."""
        self.cdp = CDPClient(
            ws_url=self.config.cdp.url,
            max_retries=self.config.cdp.max_retries,
            initial_delay=self.config.cdp.initial_delay,
            max_delay=self.config.cdp.max_delay,
        )

        # Wait for CDP to be ready
        if not await self.cdp.wait_for_ready(timeout=120.0):
            raise CDPConnectionError("CDP endpoint did not become ready")

        # Clean up stale tabs to prevent Page.enable timeouts
        # This uses browser-level WebSocket to close accumulated state
        await self.cdp.cleanup_stale_tabs()

        await self.cdp.connect()

        # Set desktop mode if configured
        if self.config.cdp.desktop_mode:
            await self.cdp.set_desktop_mode(
                width=self.config.cdp.viewport_width,
                height=self.config.cdp.viewport_height,
            )

        # Verify ChromiumRL is available (fail fast if not WootzApp)
        # NOTE: We don't enable here - we use warmup pattern per-origin
        await verify_chromiumrl_available(self.cdp)
        logger.info("ChromiumRL domain verified available (will enable per-origin)")

    async def _reset_browser_state(self):
        """Reset browser to clean state between tasks.

        Heavy pages can leave the browser sluggish. Navigating to about:blank
        and giving it time to settle helps prevent CDP timeouts on next task.
        """
        if self.cdp is None:
            return

        try:
            if await self.cdp.is_connected():
                logger.info("Resetting browser state...")
                await self.cdp.navigate("about:blank", wait_time=1.0)
                await asyncio.sleep(1.0)  # Give browser time to settle
        except Exception as e:
            # Browser may be dead - close CDP and will reconnect on next task
            logger.warning(f"Browser reset failed, will reconnect: {e}")
            try:
                await self.cdp.close()
            except:
                pass
            self.cdp = None

    async def _wait_for_container_ready(self, timeout: float = 30.0):
        """Wait for task container to be running."""
        start = time.time()
        while (time.time() - start) < timeout:
            self.task_container.reload()
            if self.task_container.status == "running":
                return
            await asyncio.sleep(0.5)

        raise RuntimeError(f"Container failed to start: {self.task_container.status}")

    async def _start_dev_server(self):
        """Start the development server in the background inside the container."""
        if not self.current_task or not self.task_container:
            return

        # Get serve command from task config
        serve_cmd = self.current_task.serve_cmd
        if not serve_cmd:
            logger.warning("No serve_cmd configured for task")
            return

        # Start server in background using nohup
        # The server runs in /testproject for Django tasks
        workdir = "/testproject" if self.current_task.repo == "django/django" else "/testbed"

        # Use nohup to keep server running after exec returns
        bg_cmd = f"cd {workdir} && nohup {serve_cmd} > /tmp/server.log 2>&1 &"

        logger.info(f"Starting dev server: {serve_cmd}")
        exit_code, output = self.task_container.exec_run(
            ["sh", "-c", bg_cmd],
            workdir=workdir,
        )

        if exit_code != 0:
            output_str = output.decode("utf-8") if isinstance(output, bytes) else str(output)
            logger.warning(f"Dev server start may have failed: {output_str}")

        # Give server time to start
        await asyncio.sleep(2)

    async def _wait_for_server_ready(self, timeout: float = 60.0):
        """Wait for the task's dev server to be ready."""
        url = self._get_task_url()
        await self._wait_for_url_ready(url, timeout)

    async def _wait_for_url_ready(self, url: str, timeout: float = 60.0):
        """Wait for a URL to become accessible."""
        start = time.time()
        logger.info(f"Waiting for {url} to be ready...")

        while (time.time() - start) < timeout:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                        if resp.status in (200, 404, 403):
                            logger.info(f"Server ready at {url}")
                            return
            except Exception as e:
                logger.debug(f"Server not ready: {e}")
            await asyncio.sleep(2)

        raise TimeoutError(f"Server not ready after {timeout}s: {url}")

    def _get_container_ip(self, container, retries: int = 10, delay: float = 2.0) -> str:
        """Get the IP address of a container on the Docker network with retry logic.

        Args:
            container: Docker container object
            retries: Number of retry attempts (default: 10)
            delay: Delay between retries in seconds (default: 2.0)

        Returns:
            Container IP address, or empty string if not found after all retries
        """
        network_name = self.config.docker.network

        for attempt in range(retries):
            container.reload()
            networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})

            # Get IP from our network first (most reliable)
            if network_name in networks:
                ip = networks[network_name].get("IPAddress", "")
                if ip:
                    return ip

            # Fallback to first available network
            for net in networks.values():
                ip = net.get("IPAddress")
                if ip:
                    return ip

            if attempt < retries - 1:
                logger.info(f"Container {container.id[:12]} IP not ready, waiting ({attempt + 1}/{retries})...")
                time.sleep(delay)

        logger.warning(f"Container {container.id[:12]} has no IP after {retries} attempts")
        return ""

    def _get_task_url(self) -> str:
        """Get the URL for the current task using container IP (for Android Chrome access)."""
        if self.task_container and self.current_task:
            ip = self._get_container_ip(self.task_container)
            if ip:
                return f"http://{ip}:{self.current_task.serve_port}/"
            # Fallback to container name (won't work from Android but might work locally)
            return f"http://{self.task_container.name}:{self.current_task.serve_port}/"
        return ""

    async def _cleanup_task(self):
        """Cleanup the current task container."""
        if self.task_container:
            try:
                logger.info(f"Removing task container: {self.task_container.name}")
                self.task_container.remove(force=True)
            except Exception as e:
                logger.debug(f"Cleanup error: {e}")
            self.task_container = None

    async def close(self):
        """Close the environment and cleanup all resources."""
        await self._cleanup_task()

        if self.cdp:
            await self.cdp.close()
            self.cdp = None

        self._started = False
        logger.info("Environment closed")

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, *args):
        """Async context manager exit."""
        await self.close()
