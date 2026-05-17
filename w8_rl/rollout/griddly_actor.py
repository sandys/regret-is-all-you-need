import asyncio
import base64
import logging
import ray
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

from w8_rl.env.griddly_env import GriddlyEnv
from w8_rl.rewards.chromiumrl import (
    capture_grid_state,
    compute_grid_reward,
    extract_grid_reward_rules_from_yaml,
    load_grid_reward_rules,
)
from w8_rl.rollout.messages import ObsRef
from w8_rl.rollout.config import RolloutConfig

logger = logging.getLogger(__name__)

NOOP_ACTIONS = {
    "",
    "none",
    "null",
    "noop",
    "no_op",
    "wait",
    "request_grid",
    "inspect",
    "observe",
    "look",
    "get_grid",
    "get_state",
}
VALID_KEY_ACTIONS = {
    "w",
    "a",
    "s",
    "d",
    "up",
    "down",
    "left",
    "right",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
}


@ray.remote
class GriddlyEnvActor:
    """
    Adapter for GriddlyEnv to match EnvActor's interface for Tinker.
    This allows GriddlyEnv to be used with TinkerEnvAdapter and W8RLEnvGroupBuilder.
    """

    def __init__(self, env_id: int, config: RolloutConfig):
        self.env_id = env_id
        self.config = config
        self.env: Optional[GriddlyEnv] = None
        self.epoch = 0
        self.step_id = 0
        self.task_payload: Dict[str, Any] = {}
        self.task_id = ""

    async def boot(self) -> bool:
        """Mock boot method to satisfy Ray wait patterns if needed."""
        return True

    async def reset_external(self, task_payload: Dict[str, Any]) -> Tuple[ObsRef, int, int]:
        """
        Reset environment for Tinker.

        Args:
            task_payload: Task configuration dict.

        Returns:
            Tuple (obs_ref, epoch, step_id)
        """
        self.task_payload = task_payload
        self.task_id = task_payload.get("instance_id", task_payload.get("task_id", ""))

        # Increment epoch
        self.epoch += 1
        self.step_id = 0

        # Initialize GriddlyEnv
        # Note: GriddlyEnv needs a CDP URL. We assume it's set in env vars or config.
        # TinkerEnvAdapter usually runs on the same node or Ray cluster.
        # We might need to ensure the configured Android container is accessible.

        logger.info(f"GriddlyEnvActor {self.env_id}: Initializing task {self.task_id}")

        # Close previous env if exists
        if self.env:
            await self.env.cleanup()

        task_dir = task_payload.get("task_dir")
        level = task_payload.get("level", 0)
        self.env = GriddlyEnv(
            task_id=self.task_id,
            cdp_url=self.config.cdp_url,
            task_dir=task_dir,
            level=level,
        )

        # Setup and Load
        await self.env.setup()
        await self.env.load_game()

        # Wait for game to stabilize
        await asyncio.sleep(3.0)
        await self._initialize_grid_rewards()

        # Capture Initial State
        return await self._capture_state()

    async def step_external(
        self, action: str, epoch: int, step_id: int
    ) -> Tuple[ObsRef, float, bool, Dict[str, Any]]:
        """
        Execute step for Tinker.

        Args:
            action: Action string (e.g., "w", "a", "s", "d")
            epoch: Expected epoch
            step_id: Expected step_id
        Returns:
            Tuple (obs_ref, reward, done, info)
        """
        if epoch != self.epoch:
            raise ValueError(f"Epoch mismatch: {epoch} != {self.epoch}")
        if step_id != self.step_id:
            raise ValueError(f"Step ID mismatch: {step_id} != {self.step_id}")
        if not self.env:
            raise RuntimeError("Environment not initialized")

        clean_action, tool_type = self._normalize_action(action)

        # Use GriddlyEnv's action parser if available for intelligent mapping
        if self.env and self.env.action_parser:
            original_action = clean_action
            clean_action = self.env.action_parser.map_action(clean_action)
            if clean_action != original_action:
                logger.debug(f"Action mapped: {original_action} -> {clean_action}")
        else:
            # Fallback: basic mapping for common patterns
            # Map integer strings to keys based on typical conventions
            int_map = {"0": "w", "1": "a", "2": "s", "3": "d"}
            if clean_action in int_map:
                clean_action = int_map[clean_action]

            # Map words to keys if needed
            word_map = {"up": "w", "down": "s", "left": "a", "right": "d", 
                       "forward": "w", "backward": "s"}
            if clean_action in word_map:
                clean_action = word_map[clean_action]

        clean_action = str(clean_action).lower().strip()
        direction_aliases = {
            "north": "up",
            "south": "down",
            "west": "left",
            "east": "right",
        }
        clean_action = direction_aliases.get(clean_action, clean_action)

        if tool_type in NOOP_ACTIONS or clean_action in NOOP_ACTIONS:
            return await self._complete_step(
                action=clean_action or tool_type or "noop",
                reward=0.0,
                reward_breakdown={
                    "source": "action_parser",
                    "enabled": False,
                    "reason": "observation_or_noop_tool",
                    "tool_type": tool_type or "",
                },
                count_env_step=True,
            )

        if clean_action not in VALID_KEY_ACTIONS:
            logger.warning(
                "GriddlyEnvActor %s: invalid action %r from raw action %r; treating as no-op",
                self.env_id,
                clean_action,
                action,
            )
            return await self._complete_step(
                action=clean_action,
                reward=0.0,
                reward_breakdown={
                    "source": "action_parser",
                    "enabled": False,
                    "reason": "invalid_action_noop",
                    "tool_type": tool_type or "",
                },
                count_env_step=True,
            )

        # Execute step
        # take_screenshot=False for optimization (we use game-state div)
        step_result = await self.env.step(clean_action, take_screenshot=False)

        reward, reward_breakdown = await self._compute_cdp_grid_reward()
        self.env.reward_history.append(reward)

        return await self._complete_step(
            action=clean_action,
            reward=reward,
            reward_breakdown=reward_breakdown,
            provided_screenshot_b64=step_result.get("observation"),
            done_hint=bool(step_result.get("done", False)),
            count_env_step=False,
        )

    async def close_external(self) -> None:
        """Cleanup environment."""
        if self.env:
            await self.env.cleanup()
            self.env = None

    async def _capture_state(
        self, provided_screenshot_b64: Optional[str] = None
    ) -> Tuple[ObsRef, int, int]:
        """Capture screenshot and game state, returning ObsRef."""
        if not self.env:
            raise RuntimeError("Env is None")

        if provided_screenshot_b64:
            screenshot_b64 = provided_screenshot_b64
        else:
            # OPTIMIZATION: Don't take screenshot automatically
            screenshot_b64 = None
            # screenshot_b64 = await self.env.take_screenshot()

        screenshot_dir = Path(f"/tmp/rollout/screenshots/{self.env_id}")
        screenshot_dir.mkdir(parents=True, exist_ok=True)
        screenshot_path = screenshot_dir / f"epoch{self.epoch}_step{self.step_id}.png"

        final_screenshot_path = ""
        if screenshot_b64:
            try:
                data = base64.b64decode(screenshot_b64)
                with open(screenshot_path, "wb") as f:
                    f.write(data)
                final_screenshot_path = str(screenshot_path)
            except Exception as e:
                logger.error(f"Failed to save screenshot: {e}")

        # Get textual game state
        game_state = await self.env.get_game_state()

        obs_ref = ObsRef(
            env_id=self.env_id,
            episode_epoch=self.epoch,
            step_id=self.step_id,
            screenshot_path=final_screenshot_path,
            url=self.env.game_url,
            signals={"raw_game_state": game_state},
        )

        return obs_ref, self.epoch, self.step_id

    def _normalize_action(self, action: Any) -> Tuple[str, Optional[str]]:
        """Extract a movement command from tagged/plain/JSON tool-style model output."""
        import json
        import re

        raw = "" if action is None else str(action).strip()
        content: Any = raw
        tool_type: Optional[str] = None

        if "<action" in raw.lower():
            # The renderer may wrap raw text in an outer <action> tag even when the
            # model already emitted a nested <action>move</action>. Split on the
            # last opening tag so we keep the actual command, not the thought text.
            parts = re.split(r"<action[^>]*>", raw, flags=re.IGNORECASE)
            tail = parts[-1] if parts else raw
            content = re.split(r"</action>", tail, flags=re.IGNORECASE)[0].strip()

        if isinstance(content, str) and content.startswith("{"):
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                data = None

            if isinstance(data, dict):
                raw_tool = data.get("type") or data.get("tool") or data.get("name")
                if raw_tool is not None:
                    tool_type = str(raw_tool).lower().strip()

                for field in ("content", "action", "direction", "key", "command", "move"):
                    if data.get(field) is not None:
                        content = data[field]
                        break
                else:
                    content = tool_type or ""

        if isinstance(content, dict):
            for field in ("content", "action", "direction", "key", "command", "move"):
                if content.get(field) is not None:
                    content = content[field]
                    break
            else:
                content = content.get("type", "")

        text = str(content).lower().strip()
        text = re.sub(r"<[^>]+>", " ", text).strip()

        if text in VALID_KEY_ACTIONS or text in NOOP_ACTIONS:
            return text, tool_type

        movement_patterns = (
            r"(?:final action|next action|chosen command|command|action)\s*(?:is|:)?\s*"
            r"(up|down|left|right|north|south|east|west|w|a|s|d|1|2|3|4)\b",
            r"\b(?:move|go|press|choose|take)\s+"
            r"(up|down|left|right|north|south|east|west|w|a|s|d|1|2|3|4)\b",
            r"\b(up|down|left|right|north|south|east|west|w|a|s|d|1|2|3|4)\s*$",
        )
        for pattern in movement_patterns:
            matches = re.findall(pattern, text)
            if matches:
                return str(matches[-1]).lower().strip(), tool_type

        return text, tool_type

    async def _complete_step(
        self,
        action: str,
        reward: float,
        reward_breakdown: Dict[str, Any],
        provided_screenshot_b64: Optional[str] = None,
        done_hint: bool = False,
        count_env_step: bool = False,
    ) -> Tuple[ObsRef, float, bool, Dict[str, Any]]:
        """Capture the post-action state and package the EnvActor step result."""
        if not self.env:
            raise RuntimeError("Environment not initialized")

        if count_env_step:
            self.env.steps += 1
            self.env.action_history.append(action)
            self.env.reward_history.append(reward)

        game_state = await self.env.get_game_state()
        try:
            visual_grid, agent_pos, goal_pos, rows = self.env._parse_map_to_grid(game_state)
        except Exception as e:
            logger.warning(
                "GriddlyEnvActor %s: failed to parse grid during step completion: %s",
                self.env_id,
                e,
            )
            visual_grid, agent_pos, goal_pos, rows = "", None, None, []

        done = done_hint or self._is_terminal_game_state(game_state)
        if self.env.steps >= self.env.max_steps:
            done = True

        self.step_id += 1

        obs_ref, _, _ = await self._capture_state(
            provided_screenshot_b64=provided_screenshot_b64
        )
        obs_ref.signals["visual_grid"] = visual_grid
        obs_ref.signals["agent_pos"] = agent_pos
        obs_ref.signals["goal_pos"] = goal_pos
        obs_ref.signals["rows"] = rows
        obs_ref.signals["valid_moves"] = self._get_valid_moves(rows, agent_pos)
        obs_ref.signals["visited_states_count"] = len(self.env.visited_states)
        obs_ref.signals["recent_moves"] = (
            self.env.recent_moves[-6:] if self.env.recent_moves else []
        )
        obs_ref.signals["grid_reward_enabled"] = self.env.grid_reward_enabled
        obs_ref.signals["step"] = self.step_id
        obs_ref.signals["max_steps"] = self.env.max_steps

        info = {
            "action": action,
            "steps": self.step_id,
            "game_state": game_state,
            "reward_breakdown": reward_breakdown,
            "signals": obs_ref.signals,
        }

        return obs_ref, reward, done, info

    async def _initialize_grid_rewards(self) -> None:
        """Initialize ChromiumRL grid rewards for the browser-backed Griddly env."""
        if not self.env or not self.env.cdp or not self.env.use_grid_rewards:
            return

        self.env.grid_reward_enabled = False
        self.env.last_grid_state = None

        try:
            if self.env.task_dir:
                reward_yaml = Path(self.env.task_dir) / "griddly.yaml"
            else:
                reward_yaml = Path(f"tasks/{self.task_id}/griddly.yaml")
            reward_rules = extract_grid_reward_rules_from_yaml(reward_yaml)
            rules_loaded = await load_grid_reward_rules(
                self.env.cdp,
                game_name=self.env.game_name,
                custom_rules=reward_rules,
            )
            if not rules_loaded:
                logger.warning(
                    "GriddlyEnvActor %s: no grid reward rules loaded for %s",
                    self.env_id,
                    self.env.game_name,
                )
                return

            grid_data = await capture_grid_state(self.env.cdp)
            grid = grid_data.get("grid", [])
            if not grid:
                logger.warning(
                    "GriddlyEnvActor %s: ChromiumRL returned empty initial grid",
                    self.env_id,
                )
                return

            self.env.last_grid_state = grid
            self.env.grid_reward_enabled = True
            logger.info(
                "GriddlyEnvActor %s: ChromiumRL grid rewards enabled (%s rows)",
                self.env_id,
                len(grid),
            )
        except Exception as e:
            logger.warning(
                "GriddlyEnvActor %s: failed to initialize grid rewards: %s",
                self.env_id,
                e,
            )

    async def _compute_cdp_grid_reward(self) -> Tuple[float, Dict[str, Any]]:
        """Return the reward computed by ChromiumRL.computeGridReward."""
        if not self.env or not self.env.cdp or not self.env.use_grid_rewards:
            return 0.0, {"source": "cdp_grid", "enabled": False, "reason": "disabled"}

        if not self.env.grid_reward_enabled:
            await self._initialize_grid_rewards()

        try:
            current_grid_data = await capture_grid_state(self.env.cdp)
            current_grid = current_grid_data.get("grid", [])
            previous_grid = self.env.last_grid_state

            if not previous_grid or not current_grid:
                self.env.last_grid_state = current_grid or previous_grid
                return 0.0, {
                    "source": "cdp_grid",
                    "enabled": self.env.grid_reward_enabled,
                    "reason": "missing_previous_or_current_grid",
                    "previous_rows": len(previous_grid or []),
                    "current_rows": len(current_grid or []),
                }

            reward = await compute_grid_reward(
                self.env.cdp,
                previous_grid=previous_grid,
                current_grid=current_grid,
            )
            self.env.last_grid_state = current_grid
            return reward, {
                "source": "cdp_grid",
                "enabled": True,
                "previous_rows": len(previous_grid),
                "current_rows": len(current_grid),
            }
        except Exception as e:
            logger.warning(
                "GriddlyEnvActor %s: ChromiumRL grid reward failed: %s",
                self.env_id,
                e,
            )
            return 0.0, {
                "source": "cdp_grid",
                "enabled": False,
                "reason": str(e),
            }

    def _is_terminal_game_state(self, game_state: str) -> bool:
        """Detect browser-reported Griddly termination from #game-state."""
        state = (game_state or "").lower()
        return "status: won" in state or "status: terminated" in state

    def _get_valid_moves(self, rows, agent_pos):
        """Helper to compute valid moves for prompt."""
        if not rows or not agent_pos:
            return []
        col, row = agent_pos
        moves = []
        def passable(cell):
            return str(cell).strip() not in {"w"}

        # Up
        if row > 0 and passable(rows[row - 1][col]):
            moves.append("up")
        # Down
        if row < len(rows) - 1 and passable(rows[row + 1][col]):
            moves.append("down")
        # Left
        if col > 0 and passable(rows[row][col - 1]):
            moves.append("left")
        # Right
        if col < len(rows[0]) - 1 and passable(rows[row][col + 1]):
            moves.append("right")

        return moves
