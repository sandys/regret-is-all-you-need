import asyncio
import base64
import logging
import uuid
import ray
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

from w8_rl.env.griddly_env import GriddlyEnv
from w8_rl.env.griddly_action_parser import GriddlyActionParser
from w8_rl.rollout.messages import ObsRef
from w8_rl.rollout.config import RolloutConfig

logger = logging.getLogger(__name__)


@ray.remote
class GriddlyEnvActor:
    """
    Adapter for GriddlyEnv to match EnvActor's interface for Tinker.
<<<<<<< HEAD
=======

>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
    This allows GriddlyEnv to be used with TinkerEnvAdapter and W8RLEnvGroupBuilder.
    """

    def __init__(self, env_id: int, config: RolloutConfig):
        self.env_id = env_id
        self.config = config
        self.env: Optional[GriddlyEnv] = None
<<<<<<< HEAD
=======

>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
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
        # We might need to ensure android-world container is accessible.

        logger.info(f"GriddlyEnvActor {self.env_id}: Initializing task {self.task_id}")

        # Close previous env if exists
        if self.env:
            await self.env.cleanup()

        task_dir = task_payload.get("task_dir")
<<<<<<< HEAD
        level = task_payload.get("level", 0)
        self.env = GriddlyEnv(task_id=self.task_id, cdp_url=self.config.cdp_url, task_dir=task_dir, level=level)
=======
        self.env = GriddlyEnv(task_id=self.task_id, cdp_url=self.config.cdp_url, task_dir=task_dir)
>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)

        # Setup and Load
        await self.env.setup()
        await self.env.load_game()

        # Wait for game to stabilize
        await asyncio.sleep(3.0)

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
<<<<<<< HEAD
=======

>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
        Returns:
            Tuple (obs_ref, reward, done, info)
        """
        if epoch != self.epoch:
            raise ValueError(f"Epoch mismatch: {epoch} != {self.epoch}")
        if step_id != self.step_id:
            raise ValueError(f"Step ID mismatch: {step_id} != {self.step_id}")
<<<<<<< HEAD
=======

>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
        if not self.env:
            raise RuntimeError("Environment not initialized")

        # Parse action (simple mapping or raw)
        # Tinker renderer sends "w", "a", "s", "d" wrapped in XML or JSON usually,
        # but W8RLRenderer.tokens_to_action might strip it down.
        # We need to handle what Tinker sends.
<<<<<<< HEAD
=======

>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
        # Strip action tags if present (Tinker might send <action>...</action>)
        clean_action = action
        if "<action>" in action:
            import re

            match = re.search(r"<action.*?>(.*?)</action>", action, re.DOTALL)
            if match:
                content = match.group(1).strip()
                # Try JSON
                if content.startswith("{"):
                    import json

                    try:
                        data = json.loads(content)
                        clean_action = data.get("content", data.get("type", ""))
                    except:
                        clean_action = content
                else:
                    clean_action = content

        # Normalize action string
        clean_action = clean_action.lower().strip()
        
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

        # Execute step
        # take_screenshot=False for optimization (we use game-state div)
        step_result = await self.env.step(clean_action, take_screenshot=False)

        # Get Game State for logic/reward
        game_state = await self.env.get_game_state()

        # Parse grid to get positions
        visual_grid, agent_pos, goal_pos, rows = self.env._parse_map_to_grid(game_state)

<<<<<<< HEAD
        done = step_result["done"]
=======
        done = False
>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
        reward = 0.0

        if agent_pos:
            is_goal = goal_pos is None  # Victory if goal disappears
            reward = await self.env.calculate_reward(agent_pos, is_goal)
<<<<<<< HEAD
            # if is_goal:
            #    done = True  # DISABLED: Keep playing for demo video
            #    reward += 10.0  # Victory bonus
=======
            # Disable auto-termination on missing goal to prevent premature stop in non-maze games
            # if is_goal:
            #     done = True
            #     reward += 10.0  # Victory bonus
>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)

        # Check max steps
        if self.env.steps >= self.env.max_steps:
            done = True

        # Update internal step
        self.step_id += 1

        # Capture Obs
        obs_ref, _, _ = await self._capture_state(
            provided_screenshot_b64=step_result["observation"]
        )
<<<<<<< HEAD
=======

>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
        # Inject parsed grid info into signals for the Renderer
        obs_ref.signals["visual_grid"] = visual_grid
        obs_ref.signals["agent_pos"] = agent_pos
        obs_ref.signals["goal_pos"] = goal_pos
        obs_ref.signals["rows"] = rows
        obs_ref.signals["valid_moves"] = self._get_valid_moves(rows, agent_pos)
        obs_ref.signals["visited_states_count"] = len(self.env.visited_states)
        obs_ref.signals["recent_moves"] = (
            self.env.recent_moves[-6:] if self.env.recent_moves else []
        )
        obs_ref.signals["step"] = self.step_id
        obs_ref.signals["max_steps"] = self.env.max_steps

        info = {"action": clean_action, "steps": self.step_id, "game_state": game_state}

        return obs_ref, reward, done, info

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

<<<<<<< HEAD
=======
        # Save screenshot to disk (ObsRef expects a path)
>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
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

    def _get_valid_moves(self, rows, agent_pos):
        """Helper to compute valid moves for prompt."""
        if not rows or not agent_pos:
            return []
<<<<<<< HEAD
=======

>>>>>>> d9ea633 (griddly benchmark complete integration of griddly with tinker)
        col, row = agent_pos
        moves = []
        # Up
        if row > 0 and rows[row - 1][col] in [".", "x"]:
            moves.append("up")
        # Down
        if row < len(rows) - 1 and rows[row + 1][col] in [".", "x"]:
            moves.append("down")
        # Left
        if col > 0 and rows[row][col - 1] in [".", "x"]:
            moves.append("left")
        # Right
        if col < len(rows[0]) - 1 and rows[row][col + 1] in [".", "x"]:
            moves.append("right")

        return moves
