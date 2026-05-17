"""
Design2Code environment core.

Provides a minimal async environment for Design2Code tasks that:
- Loads TaskSpec from tasks/
- Accepts generated HTML as the action
- Computes rewards via RewardCollector.collect_design2code
"""

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from w8_rl.openhands.reward_collector import RewardCollector
from w8_rl.tasks.executor import TaskExecutor
from w8_rl.tasks.spec import TaskSpec

logger = logging.getLogger(__name__)


class Design2CodeEnv:
    """Core Design2Code environment for OpenEnv/SkyRL adapters."""

    def __init__(
        self,
        cdp_url: str,
        docker_network: str,
        tasks_dir: Optional[Path] = None,
        android_container: str = "griddly-android-world",
        skip_visual: bool = False,
    ):
        self._executor = TaskExecutor(tasks_dir=tasks_dir, network=docker_network)
        self._collector = RewardCollector(
            cdp_url=cdp_url,
            docker_network=docker_network,
            android_container_name=android_container,
            skip_visual=skip_visual,
        )

        self._spec: Optional[TaskSpec] = None
        self._step_count = 0
        self._done = False

    def _ensure_design2code(self, spec: TaskSpec) -> None:
        if not spec.is_design2code:
            raise ValueError(f"Task {spec.instance_id} is not a Design2Code task")
        issues = spec.validate()
        if issues:
            raise ValueError(f"Design2Code task invalid: {issues}")

    async def reset(
        self,
        instance_id: str,
        problem_statement: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load task metadata and return prompt/metadata."""
        spec = self._executor.load_task(instance_id)
        self._ensure_design2code(spec)

        self._spec = spec
        self._step_count = 0
        self._done = False

        prompt = problem_statement or spec.problem_statement or (
            "Generate HTML/CSS to match the reference screenshot."
        )

        return {
            "prompt": prompt,
            "metadata": {
                "instance_id": spec.instance_id,
                "task_type": "design2code",
                "reference_image_path": str(spec.reference_image) if spec.reference_image else None,
                "reference_html_path": (
                    str(spec.reference_html_path) if spec.reference_html_path else None
                ),
                "category": spec.category,
            },
        }

    async def step(
        self,
        generated_html: str,
        run_official_eval: bool = False,
    ) -> Tuple[float, Dict[str, Any], bool]:
        """Evaluate generated HTML and return reward + info."""
        if self._done:
            raise RuntimeError("Episode already done. Call reset() to start a new one.")
        if self._spec is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if not generated_html:
            raise ValueError("generated_html is required for Design2Code step()")

        self._step_count += 1

        bundle = await self._collector.collect_design2code(
            instance_id=self._spec.instance_id,
            generated_html=generated_html,
            reference_image_path=str(self._spec.reference_image),
            reference_html_path=(
                str(self._spec.reference_html_path) if self._spec.reference_html_path else None
            ),
            run_official_eval=run_official_eval,
        )

        reward = bundle.combined
        self._done = True

        info = {
            "instance_id": self._spec.instance_id,
            "step_count": self._step_count,
            "reward_bundle": bundle.to_dict(),
            "combined_reward": reward,
        }
        return reward, info, self._done

    def close(self) -> None:
        """Clean up resources."""
        try:
            asyncio.get_running_loop()
            # If we're already on an event loop, leave async cleanup to caller.
            self._collector.close()
            return
        except RuntimeError:
            pass

        try:
            asyncio.run(self.aclose())
        except Exception as exc:
            logger.warning(f"Design2CodeEnv cleanup failed: {exc}")

    async def aclose(self) -> None:
        """Async cleanup for CDP connections."""
        if getattr(self._collector, "_cdp", None):
            try:
                await self._collector._cdp.close()
            except Exception as exc:
                logger.warning(f"CDP close failed: {exc}")
            self._collector._cdp = None
        self._collector.close()
