"""
SkyRL-compatible environment wrapper for Design2Code tasks.

Provides BaseTextEnv implementation that evaluates generated HTML using
RewardCollector (visual/semantic/chromiumrl + ground-truth).
"""

import asyncio
import logging
from typing import Any, Dict, Optional, Tuple

from w8_rl.env.design2code_env import Design2CodeEnv
from w8_rl.skyrl.env.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
)

logger = logging.getLogger(__name__)


class Design2CodeSkyRLEnv(BaseTextEnv):
    """SkyRL-compatible wrapper for Design2Code tasks."""

    def __init__(
        self,
        instance_id: str,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = "griddly-ray-w8-rl",
        max_turns: int = 1,
        run_official_eval: bool = False,
    ):
        super().__init__()
        self.instance_id = instance_id
        self.cdp_url = cdp_url
        self.docker_network = docker_network
        self.max_turns = max_turns
        self.run_official_eval = run_official_eval

        self._env = Design2CodeEnv(
            cdp_url=cdp_url,
            docker_network=docker_network,
        )
        self._event_loop = None
        self._metadata: Dict[str, Any] = {}

    def _get_event_loop(self) -> asyncio.AbstractEventLoop:
        if self._event_loop is None or self._event_loop.is_closed():
            self._event_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._event_loop)
        return self._event_loop

    def _run_async(self, coro):
        loop = self._get_event_loop()
        return loop.run_until_complete(coro)

    def init(self, prompt: ConversationType) -> Tuple[ConversationType, Dict[str, Any]]:
        result = self._run_async(self._env.reset(self.instance_id))
        self.turns = 0
        self._metadata = result["metadata"]

        initial_prompt: ConversationType = [
            {"role": "user", "content": result["prompt"]}
        ]
        return initial_prompt, dict(self._metadata)

    def _extract_html(self, action: str) -> str:
        html = action.strip()
        if "<action>" in html and "</action>" in html:
            start = html.find("<action>") + len("<action>")
            end = html.find("</action>")
            html = html[start:end].strip()
        return html

    def step(self, action: str) -> BaseTextEnvStepOutput:
        if self.turns >= self.max_turns:
            return {
                "observations": [{"role": "assistant", "content": "Max turns reached."}],
                "reward": 0.0,
                "done": True,
                "metadata": {"turns": self.turns, "max_turns": self.max_turns},
            }

        self.turns += 1
        html = self._extract_html(action)

        reward, info, done = self._run_async(
            self._env.step(html, run_official_eval=self.run_official_eval)
        )

        return {
            "observations": [{"role": "assistant", "content": "Design2Code evaluation complete."}],
            "reward": reward,
            "done": done,
            "metadata": info,
            "postprocessed_action": html,
        }

    def close(self):
        try:
            self._run_async(self._env.aclose())
        except Exception as exc:
            logger.warning(f"Design2Code async close failed: {exc}")
        self._env.close()
