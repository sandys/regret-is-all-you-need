"""Griddly game environment using CDP for browser automation."""

import asyncio
import base64
import json
import os
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

from w8_rl.browser.cdp_client import CDPClient
from w8_rl.env.griddly_action_parser import GriddlyActionParser
from w8_rl.rewards.chromiumrl import (
    capture_grid_state,
    compute_grid_reward,
    extract_grid_reward_rules_from_yaml,
    load_grid_reward_rules,
)


class GriddlyEnv:
    """Environment for Griddly maze game using CDP."""


    def __init__(self, task_id: str, cdp_url: Optional[str] = None, task_dir: Optional[str] = None, level: int = 0):
        self.task_id = task_id
        self.task_dir = task_dir
        self.android_container = os.environ.get("ANDROID_CONTAINER", "griddly-android-world")

        # CDP URL - use the Android container hostname on the Docker network.
        if cdp_url is None:
            cdp_url = os.environ.get("CDP_URL", "http://griddly-android-world:9224")
        # Convert http to ws for WebSocket
        self.cdp_url = cdp_url.replace("http://", "ws://").replace("https://", "wss://")

        # Resolve metadata path
        if self.task_dir:
            metadata_path = Path(self.task_dir) / "metadata.json"
        else:
            metadata_path = Path(f"tasks/{self.task_id}/metadata.json")

        with open(metadata_path) as f:
            self.metadata = json.load(f)

        self.game_url = self.metadata.get("game_url", "wootzapp://wootz-griddly")

        # CDP client
        self.cdp: Optional[CDPClient] = None

        # Key code mappings for CDP Input.dispatchKeyEvent
        self.key_map = {
            "w": {"key": "w", "code": "KeyW", "windowsVirtualKeyCode": 87},
            "a": {"key": "a", "code": "KeyA", "windowsVirtualKeyCode": 65},
            "s": {"key": "s", "code": "KeyS", "windowsVirtualKeyCode": 83},
            "d": {"key": "d", "code": "KeyD", "windowsVirtualKeyCode": 68},
        }

        self.steps = 0
        self.max_steps = self.metadata.get("max_steps", 200)

        # For tracking
        self.action_history = []
        self.reward_history = []
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Dynamic programming state tracking
        self.visited_states = set()  # Track (col, row) positions visited
        self.position_visit_count = {}  # Count visits to each position
        self.recent_moves = []  # Last N moves for loop detection        
        # Action parser for intelligent key mapping
        self.action_parser: Optional[GriddlyActionParser] = None
        
        # Grid-based reward tracking
        self.use_grid_rewards = self.metadata.get("use_grid_rewards", True)
        self.game_name = self.metadata.get("game_name", "zelda")  # For rule loading
        self.last_grid_state: Optional[list] = None  # Previous grid for diff
        self.grid_reward_enabled = False
        self.grid_reward_pair_rewards: dict[tuple[str, str], float] = {}
        
        # Multi-level progression tracking
        self.current_level = level
        self.fixed_level = True  # Always lock to the assigned level in curriculum/training mode
        self.levels_completed = 0
        self.total_levels = 5  # Will be detected from YAML if available

    async def setup(self):
        """Setup CDP connection."""
        print(f"[GriddlyEnv] Setting up task {self.task_id}")

        # Config is pushed by orchestration script, so we skip it here to avoid race conditions
        # But for multi-game training, we MUST push it here.
        await asyncio.to_thread(self._push_game_config)
        
        # Initialize action parser from YAML
        if self.task_dir:
            yaml_file = Path(self.task_dir) / "griddly.yaml"
        else:
            yaml_file = Path(f"tasks/{self.task_id}/griddly.yaml")
        
        if yaml_file.exists():
            self.action_parser = GriddlyActionParser(str(yaml_file))
            print(f"[GriddlyEnv] Detected action scheme: {self.action_parser.action_scheme}")
            print(f"[GriddlyEnv] {self.action_parser.get_control_description()}")
        else:
            print(f"[GriddlyEnv] Warning: YAML not found at {yaml_file}, using default cardinal mapping")
            self.action_parser = GriddlyActionParser()  # Use defaults

        # 2. Connect to CDP with retry logic
        print(f"[GriddlyEnv] Connecting to CDP at {self.cdp_url}...")
        max_retries = 3
        retry_delay = 5

        for attempt in range(max_retries):
            try:
                self.cdp = CDPClient(ws_url=self.cdp_url, use_browser_websocket=False)

                # Wait for CDP to be ready
                ready = await self.cdp.wait_for_ready(timeout=30)
                if not ready:
                    raise RuntimeError(f"CDP not ready at {self.cdp_url} after 30s")

                # Clean up stale tabs to ensure we connect to the active/foreground tab
                # This fixes issues where navigate() affects a background tab
                print("[GriddlyEnv] Cleaning up stale tabs...")
                await self.cdp.cleanup_stale_tabs()

                # Connect to browser
                await self.cdp.connect()

                # Enable Page domain
                await self.cdp.send("Page.enable")

                print("[GriddlyEnv] CDP connected successfully")
                return

            except Exception as e:
                print(
                    f"[GriddlyEnv] CDP connection attempt {attempt + 1}/{max_retries} failed: {e}"
                )
                if attempt < max_retries - 1:
                    print(f"[GriddlyEnv] Retrying in {retry_delay} seconds...")
                    await asyncio.sleep(retry_delay)
                else:
                    raise RuntimeError(
                        f"Failed to connect to CDP after {max_retries} attempts: {e}"
                    )

    def _push_game_config(self):
        """Push griddly.yaml to emulator using exact docker exec flow."""
        # Use task_dir if provided, else construct from task_id
        if self.task_dir:
            yaml_file = Path(self.task_dir) / "griddly.yaml"
        else:
            # Inside container, tasks are at /home/ray/app/tasks
            yaml_file = Path("/home/ray/app/tasks") / self.task_id / "griddly.yaml"

        if not yaml_file.exists():
            print(f"[GriddlyEnv] Warning: {yaml_file} not found, skipping push")
            return

        # Use host script flow: docker exec <android_container> adb ...
        # self.android_container defaults to 'griddly-android-world'
        container = self.android_container
        dest_dir = "/storage/emulated/0/Android/data/com.wootzapp.web/files/griddly"
        
        try:
            # 0. CLEAR APP DATA (Fresh Start)
            print(f"[GriddlyEnv] Clearing app data for {container}...")
            subprocess.run(
                ["docker", "exec", container, "adb", "shell", "pm", "clear", "com.wootzapp.web"],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            
            # 1. Push to the Android container. docker cp streams the local file
            # through the Docker API and does not depend on /tmp write ownership.
            print(f"[GriddlyEnv] Pushing {self.task_id} config to {container} /tmp...")
            subprocess.run(
                ["docker", "cp", str(yaml_file), f"{container}:/tmp/griddly.yaml"],
                check=True,
            )

            # 2. MKDIR on emulator (Step 2 from run_all_tasks.sh)
            subprocess.run(
                ["docker", "exec", container, "adb", "shell", "mkdir", "-p", dest_dir],
                check=True, stdout=subprocess.DEVNULL
            )

            # 3. PUSH from /tmp to emulator storage (Step 3 from run_all_tasks.sh)
            subprocess.run(
                ["docker", "exec", container, "adb", "push", "/tmp/griddly.yaml", f"{dest_dir}/griddly.yaml"],
                check=True, stdout=subprocess.DEVNULL
            )
            
            print(f"[GriddlyEnv] Successfully pushed config for {self.task_id} using docker flow")
            
        except Exception as e:
            print(f"[GriddlyEnv] ERROR in docker config push: {e}")

    async def load_game(self, wait_time: float = 5.0):
        """Load wootzapp://wootz-griddly and advance to requested level."""
        if self.cdp is None:
            raise RuntimeError("CDP client not initialized")

        print(f"[GriddlyEnv] Navigating to {self.game_url}")

        # Navigate to base game (Level 0)
        await self.cdp.navigate(self.game_url, wait_time=wait_time)
        print("[GriddlyEnv] Game loaded (CDP navigate)")
        
        # Advance to requested level if needed
        if self.current_level > 0:
            print(f"[GriddlyEnv] Advancing to Level {self.current_level} (clicking Next Level {self.current_level} times)...")
            
            # Wait for initial load
            await asyncio.sleep(2.0)
            
            for i in range(self.current_level):
                print(f"[GriddlyEnv] Advancement {i+1}/{self.current_level}...")
                success = await self.click_next_level()
                if not success:
                    print(f"[GriddlyEnv] ERROR: Failed to click Next Level button on advancement {i+1}")
                    # Try one retry
                    await asyncio.sleep(1.0)
                    success = await self.click_next_level()
                    if not success:
                        print("[GriddlyEnv] FATAL: Could not advance level")
                        break
                
                # Wait for level transition
                await asyncio.sleep(2.0)
            
            print(f"[GriddlyEnv] Arrived at Level {self.current_level}")

    async def take_screenshot(self) -> str:
        """Take screenshot via CDP and return base64 data."""
        screenshot_b64 = await self.cdp.capture_screenshot(format="png")
        return screenshot_b64

    async def get_game_state(self) -> str:
        """Get game state from DOM (div#game-state). Waits up to 5s for content."""
        if not self.cdp:
            return ""

        for _ in range(10):  # Wait up to 5 seconds
            try:
                result = await self.cdp.evaluate("""
                    (function() {
                        const gameStateDiv = document.getElementById('game-state');
                        return gameStateDiv ? gameStateDiv.textContent : '';
                    })()
                """)
                game_state = result.get("result", {}).get("value", "")
                if game_state and "Map:" in game_state:
                    return game_state.strip()
            except Exception:
                pass
            await asyncio.sleep(0.5)

        print("[GriddlyEnv] Warning: game-state div is empty or not found after wait")
        return ""

    def _parse_map_to_grid(self, game_state: str) -> tuple:
        """Parse game state map into visual grid and extract key info."""
        import re

        if not game_state:
            return None, None, None, None

        # Extract map data
        map_match = re.search(r"Map: \{\{(.*?)\}\}", game_state)
        if not map_match:
            return None, None, None, None

        map_data = map_match.group(1)

        # Split into rows
        rows = []
        row_strings = map_data.split("},{")
        for row_str in row_strings:
            cells = row_str.split(",")
            rows.append(cells)

        # Extract agent position
        agent_match = re.search(r"Agent: \((\d+),(\d+)\)", game_state)
        agent_pos = (int(agent_match.group(1)), int(agent_match.group(2))) if agent_match else None

        # Extract goal positions (may be multiple in Sokoban)
        # Pattern: Goals: [(1,1), (1,2), (1,3), ...]
        goals_match = re.search(r"Goals: \[(.*?)\]", game_state)
        goal_pos = None
        if goals_match:
            goals_str = goals_match.group(1)
            # Extract first goal coordinate for display
            first_goal = re.search(r"\((\d+),(\d+)\)", goals_str)
            if first_goal:
                goal_pos = (int(first_goal.group(1)), int(first_goal.group(2)))

        # Fallback for RTS/Multi-unit games (e.g., Kill The King) where Agent/Goals aren't explicit
        # We assume Player 1 is 'Agent' and Player 2 is 'Target'
        if not agent_pos:
            # Strategy: Look for specific units. 
            # If numbers present (k1, w1), use them.
            # If not (k, w), assume P1 is in top-left half, P2 in bottom-right.
            candidates = []
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    clean_cell = cell.strip()
                    # Check for explicit P1
                    if "1" in clean_cell and clean_cell not in ["1", "2", "3", "4"]: # Exclude pure numbers if any
                        agent_pos = (c, r)
                        break
                    # Collect P1 candidates (k, w, a, h)
                    if clean_cell in ["k", "w", "a", "h"]:
                        candidates.append((c, r))
                if agent_pos: break
            
            # If no explicit "1" found, pick top-most candidate
            if not agent_pos and candidates:
                agent_pos = candidates[0]

        if not goal_pos:
            candidates = []
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    clean_cell = cell.strip()
                    # Check for explicit P2
                    if "2" in clean_cell and clean_cell not in ["1", "2", "3", "4"]:
                        goal_pos = (c, r)
                        break
                     # Collect P2 candidates
                    if clean_cell in ["k", "w", "a", "h"]:
                        candidates.append((c, r))
                if goal_pos: break
            
            # If no explicit "2" found, pick bottom-most candidate
            if not goal_pos and candidates:
                goal_pos = candidates[-1]
                # Ensure it's not the same as agent (e.g. if only 1 unit exists)
                if goal_pos == agent_pos and len(candidates) > 1:
                    goal_pos = candidates[-1]
                elif goal_pos == agent_pos:
                    goal_pos = None # Only 1 unit, no goal?

        # Format as visual grid with row/col numbers
        grid_lines = []
        # Use 3-char width for columns to handle "w1", "k2" etc.
        grid_lines.append("   " + "".join(f"{i:>3}" for i in range(len(rows[0]))))
        for i, row in enumerate(rows):
            # Pad cells to length 3
            row_display = "".join(f"{cell:>3}" for cell in row)
            grid_lines.append(f"{i:2}{row_display}")

        visual_grid = "\n".join(grid_lines)

        return visual_grid, agent_pos, goal_pos, rows

    def _metadata_chars(self, key: str, default: list[str]) -> set[str]:
        value = self.metadata.get(key, default)
        if isinstance(value, str):
            return {value}
        if not isinstance(value, list):
            return set(default)
        return {str(item) for item in value}

    def _cell_label(self, cell: str) -> str:
        char = str(cell).strip()
        legend = self.metadata.get("legend", {})
        label = legend.get(char)
        return f"'{char}' ({label})" if label else f"'{char}'"

    def _grid_has_any(self, rows: list, chars: set[str]) -> bool:
        if not rows or not chars:
            return False
        return any(str(cell).strip() in chars for row in rows for cell in row)

    def _object_positions_text(self, rows: list) -> str:
        if not rows:
            return "No grid objects detected."

        skip_chars = self._metadata_chars("position_skip_chars", [".", "w", "A"])
        positions = []
        for row_index, row in enumerate(rows):
            for col_index, cell in enumerate(row):
                char = str(cell).strip()
                if char and char not in skip_chars:
                    positions.append(f"- {self._cell_label(char)} at column {col_index}, row {row_index}")

        return "\n".join(positions) if positions else "No non-floor objects detected."

    def _metadata_bullets(self, key: str) -> str:
        value = self.metadata.get(key, [])
        if isinstance(value, str):
            return f"- {value}" if value else ""
        if isinstance(value, list):
            return "\n".join(f"- {item}" for item in value)
        if isinstance(value, dict):
            return "\n".join(f"- {name}: {detail}" for name, detail in value.items())
        return ""

    def _set_grid_reward_pair_rules(self, reward_rules: dict) -> None:
        """Keep direct object-object reward pairs from YAML-derived rules."""
        pair_rewards: dict[tuple[str, str], float] = {}
        for rule in reward_rules.get("rules", []):
            description = str(rule.get("description", ""))
            if "becomes" in description:
                continue
            subject = str(rule.get("subject", ""))
            target = str(rule.get("target", ""))
            if len(subject) != 1 or len(target) != 1:
                continue
            pair_rewards[(subject, target)] = float(rule.get("reward", 0.0))
        self.grid_reward_pair_rewards = pair_rewards

    def _reward_for_pair(self, subject: str, target: str) -> Optional[float]:
        return self.grid_reward_pair_rewards.get((subject, target))

    def _legend_text(self) -> str:
        legend = self.metadata.get("legend", {})
        if not isinstance(legend, dict) or not legend:
            return "No symbol legend provided."
        return "\n".join(f"- '{char}' = {label}" for char, label in legend.items())

    def _available_action_text(self, agent_pos: tuple, rows: list) -> tuple[list[str], str]:
        directions = {
            "up": (0, -1),
            "down": (0, 1),
            "left": (-1, 0),
            "right": (1, 0),
        }
        traversable_chars = self._metadata_chars("traversable_chars", [".", "x"])
        pushable_chars = self._metadata_chars("pushable_chars", [])
        push_destination_chars = self._metadata_chars(
            "push_destination_chars",
            list(traversable_chars | pushable_chars),
        )
        blocking_chars = self._metadata_chars("blocking_chars", ["w"])
        danger_chars = self._metadata_chars("danger_chars", [])

        valid_actions: list[str] = []
        lines: list[str] = []
        agent_col, agent_row = agent_pos
        height = len(rows)
        width = len(rows[0]) if rows else 0

        for direction, (dx, dy) in directions.items():
            next_col = agent_col + dx
            next_row = agent_row + dy
            if next_col < 0 or next_col >= width or next_row < 0 or next_row >= height:
                lines.append(f"- {direction.upper()}: blocked by edge of grid")
                continue

            cell = str(rows[next_row][next_col]).strip()
            if cell in traversable_chars:
                valid_actions.append(direction)
                extra = " This is dangerous." if cell in danger_chars else ""
                lines.append(
                    f"- {direction.upper()}: move into {self._cell_label(cell)} at "
                    f"column {next_col}, row {next_row}.{extra}"
                )
                continue

            if cell in pushable_chars:
                beyond_col = next_col + dx
                beyond_row = next_row + dy
                if (
                    0 <= beyond_col < width
                    and 0 <= beyond_row < height
                ):
                    beyond_cell = str(rows[beyond_row][beyond_col]).strip()
                    pair_reward = self._reward_for_pair(cell, beyond_cell)
                    if beyond_cell in traversable_chars:
                        valid_actions.append(direction)
                        lines.append(
                            f"- {direction.upper()}: PUSH {self._cell_label(cell)} from "
                            f"column {next_col}, row {next_row} into "
                            f"{self._cell_label(beyond_cell)} at column {beyond_col}, row {beyond_row}"
                        )
                    elif pair_reward is not None and pair_reward > 0:
                        valid_actions.append(direction)
                        lines.append(
                            f"- {direction.upper()}: PUSH/COMBINE {self._cell_label(cell)} from "
                            f"column {next_col}, row {next_row} into "
                            f"{self._cell_label(beyond_cell)} at column {beyond_col}, row {beyond_row} "
                            f"for reward {pair_reward:g}"
                        )
                    elif pair_reward is not None and pair_reward < 0:
                        lines.append(
                            f"- {direction.upper()}: AVOID pushing {self._cell_label(cell)} into "
                            f"{self._cell_label(beyond_cell)}; YAML reward is {pair_reward:g}"
                        )
                    else:
                        lines.append(
                            f"- {direction.upper()}: blocked or unproductive; no YAML reward rule for pushing "
                            f"{self._cell_label(cell)} into "
                            f"{self._cell_label(beyond_cell)}"
                        )
                else:
                    lines.append(
                        f"- {direction.upper()}: blocked; {self._cell_label(cell)} would be pushed off the grid"
                    )
                continue

            lines.append(f"- {direction.upper()}: blocked by {self._cell_label(cell)}")

        return valid_actions, "\n".join(lines)

    def _combination_plan_text(self, rows: list) -> str:
        if not rows or not self.grid_reward_pair_rewards:
            return "No immediate YAML reward-pair opportunities detected."

        directions = {
            (0, -1): "up",
            (0, 1): "down",
            (-1, 0): "left",
            (1, 0): "right",
        }
        traversable_chars = self._metadata_chars("traversable_chars", [".", "k"])
        blocking_chars = self._metadata_chars("blocking_chars", ["w"])
        height = len(rows)
        width = len(rows[0]) if rows else 0

        positions: dict[str, list[tuple[int, int]]] = {}
        for row_index, row in enumerate(rows):
            for col_index, cell in enumerate(row):
                char = str(cell).strip()
                positions.setdefault(char, []).append((col_index, row_index))

        plans: list[str] = []
        for (subject, target), reward in self.grid_reward_pair_rewards.items():
            if reward <= 0:
                continue
            for subject_col, subject_row in positions.get(subject, []):
                for target_col, target_row in positions.get(target, []):
                    dx = target_col - subject_col
                    dy = target_row - subject_row
                    if (dx, dy) not in directions:
                        continue

                    stand_col = subject_col - dx
                    stand_row = subject_row - dy
                    direction = directions[(dx, dy)]
                    if not (0 <= stand_col < width and 0 <= stand_row < height):
                        continue

                    stand_cell = str(rows[stand_row][stand_col]).strip()
                    if stand_cell in traversable_chars:
                        plans.append(
                            f"- Reward {reward:g}: stand at column {stand_col}, row {stand_row}, "
                            f"then move {direction.upper()} to push {self._cell_label(subject)} "
                            f"into {self._cell_label(target)}."
                        )
                    elif stand_cell not in blocking_chars:
                        plans.append(
                            f"- Reward {reward:g}: {self._cell_label(subject)} and "
                            f"{self._cell_label(target)} are aligned, but the stand square "
                            f"column {stand_col}, row {stand_row} is occupied by "
                            f"{self._cell_label(stand_cell)}."
                        )

        if not plans:
            return "No adjacent positive-reward pairs are currently ready to push together."
        return "\n".join(plans[:8])

    def _build_griddly_prompt(
        self,
        visual_grid: str,
        agent_pos: tuple,
        grid_rows: list,
        step: int,
        max_steps: int,
        available_actions_text: str,
        valid_actions: list[str],
        loop_warning: str,
    ) -> str:
        problem_statement = self.metadata.get("problem_statement", "Play the Griddly game.")
        game_name = self.metadata.get("game_name", "griddly")
        game_description = self.metadata.get("game_description", "")
        win_condition = self.metadata.get("win_condition", "Complete the objective.")
        action_hint = self.metadata.get(
            "action_selection_hint",
            "Choose the legal move that makes the most progress toward the objective.",
        )
        recent_moves = " -> ".join(self.recent_moves[-8:]) if self.recent_moves else "none"
        valid_action_text = ", ".join(valid_actions) if valid_actions else "none"

        sections = [
            "You are controlling an avatar in a Griddly grid game.",
            f"Game: {game_name}",
            f"Task: {problem_statement}",
            f"Description: {game_description}" if game_description else "",
            f"Win condition: {win_condition}",
            "Symbol legend:",
            self._legend_text(),
            "Game rules:",
            self._metadata_bullets("game_rules"),
            "Suggested strategy:",
            self._metadata_bullets("strategy"),
            f"Step: {step}/{max_steps}",
            f"Your position: column {agent_pos[0]}, row {agent_pos[1]}",
            f"Recent moves: {recent_moves}",
            loop_warning,
            "Current grid map:",
            visual_grid,
            "Important object positions:",
            self._object_positions_text(grid_rows),
            "Immediate reward-pair push plans:",
            self._combination_plan_text(grid_rows),
            "Available actions from your current position:",
            available_actions_text,
            f"Valid action words: {valid_action_text}",
            f"Decision hint: {action_hint}",
            "Respond with exactly one word: up, down, left, or right.",
        ]
        return "\n\n".join(section for section in sections if section)

    async def press_key(self, key: str):
        """Press a key using ADB input keyevent with intelligent YAML-based mapping."""
        # ADB keycodes for WASD and directional keys
        keycode_map = {
            "w": 51,  # KEYCODE_W
            "a": 29,  # KEYCODE_A
            "s": 47,  # KEYCODE_S
            "d": 32,  # KEYCODE_D
            # Directional mappings (from action parser)
            "up": 51,     # KEYCODE_W (maps to up)
            "down": 47,   # KEYCODE_S (maps to down)
            "left": 29,   # KEYCODE_A (maps to left)
            "right": 32,  # KEYCODE_D (maps to right)
            # Oriented mappings (often returned as strings of numbers)
            # NOTE: These override numeric keys if they clash. 
            # Ideally, we should use numeric keycodes for numbers if the game expects them.
            # But many Griddly games map '1' to 'A'.
            # "1": 29,      # KEYCODE_A (Rotate Left)
            # "2": 51,      # KEYCODE_W (Move Forward)
            # "3": 32,      # KEYCODE_D (Rotate Right)
            # "4": 47,      # KEYCODE_S (Move Backward)
        }
        
        # Add numeric key mappings (0-9 -> KEYCODE_0-KEYCODE_9)
        # ADB Keycodes: 0=7, 1=8, ... 9=16
        for i in range(10):
            keycode_map[str(i)] = 7 + i

        # Use action parser to intelligently map the key if available
        original_key = key
        if self.action_parser:
            key = self.action_parser.map_action(key)
            if key != original_key:
                print(f"[GriddlyEnv] Mapped action '{original_key}' -> '{key}'")

        # Validate and get keycode
        key_str = str(key).lower().strip()
        if key_str not in keycode_map:
            raise ValueError(f"Invalid key: {key}. Must be one of {list(keycode_map.keys())}")

        keycode = keycode_map[key_str]

        # Press key via ADB
        await asyncio.to_thread(
            subprocess.run,
            [
                "docker",
                "exec",
                self.android_container,
                "adb",
                "-s",
                "emulator-5554",
                "shell",
                "input",
                "keyevent",
                str(keycode),
            ],
            check=True,
        )

        # Delay for game to process
        await asyncio.sleep(0.3)

    async def check_level_complete(self) -> bool:
        """Check if current level is complete by detecting 'Next Level' button."""
        try:
            result = await self.cdp.send("Runtime.evaluate", {
                "expression": """
                    (() => {
                        const buttons = Array.from(document.querySelectorAll('button'));
                        const nextLevelBtn = buttons.find(b => 
                            b.textContent.toLowerCase().includes('next level') ||
                            b.textContent.toLowerCase().includes('next') ||
                            b.id === 'nextLevelButton'
                        );
                        if (!nextLevelBtn) return { found: false, visible: false, text: '' };
                        return {
                            found: true,
                            visible: nextLevelBtn && nextLevelBtn.offsetParent !== null && !nextLevelBtn.disabled,
                            text: nextLevelBtn.textContent.trim(),
                            id: nextLevelBtn.id,
                            className: nextLevelBtn.className,
                            rect: nextLevelBtn.getBoundingClientRect()
                        };
                    })()
                """,
                "returnByValue": True
            })
            
            if result and "result" in result and "value" in result["result"]:
                data = result["result"]["value"]
                if data.get("found"):
                    print(f"[GriddlyEnv] DEBUG: Found button: '{data.get('text')}' (id={data.get('id')}, visible={data.get('visible')})")
                
                return data.get("found", False) and data.get("visible", False)
        except Exception as e:
            print(f"[GriddlyEnv] Error checking level complete: {e}")
        
        return False

    async def click_next_level(self) -> bool:
        """Click the 'Next Level' button to progress."""
        try:
            result = await self.cdp.send("Runtime.evaluate", {
                "expression": """
                    (() => {
                        const buttons = Array.from(document.querySelectorAll('button'));
                        const nextLevelBtn = buttons.find(b => 
                            b.textContent.toLowerCase().includes('next level') ||
                            b.textContent.toLowerCase().includes('next') ||
                            b.id === 'nextLevelButton'
                        );
                        if (nextLevelBtn) {
                            nextLevelBtn.click();
                            return true;
                        }
                        return false;
                    })()
                """,
                "returnByValue": True
            })
            
            if result and "result" in result and "value" in result["result"]:
                clicked = result["result"]["value"]
                if clicked:
                    print(f"[GriddlyEnv] ✓ Clicked 'Next Level' button")
                    await asyncio.sleep(2.0)  # Wait for level to load
                    self.current_level += 1
                    self.levels_completed += 1
                    return True
        except Exception as e:
            print(f"[GriddlyEnv] Error clicking next level: {e}")
        
        return False

    async def step(self, action: str, take_screenshot: bool = True) -> Dict[str, Any]:
        """Execute action and return observation."""
        await self.press_key(action)
        self.steps += 1
        self.action_history.append(action)
        
        # Wait a bit for game state to update
        await asyncio.sleep(0.1)
        
        # Wait a bit for game state to update
        await asyncio.sleep(0.1)
        
        # Initialize level_complete
        level_complete = False
        
        # Log game state after action (cleaner format)
        try:
            game_state = await self.get_game_state()
            if not game_state:
                print(f"[GriddlyEnv] Step {self.steps}: Action='{action}' (empty game state)")
            else:
                # Parse to get visual grid and positions
                visual_grid, agent_pos, goal_pos, grid_rows = self._parse_map_to_grid(game_state)
                
                if agent_pos and goal_pos and visual_grid:
                    print(f"\n[GriddlyEnv] === Step {self.steps}: Action '{action}' ===")
                    print(f"Level {self.current_level + 1} | Agent@({agent_pos[0]},{agent_pos[1]}) → Goal@({goal_pos[0]},{goal_pos[1]})")
                    print(f"Grid State:")
                    print(visual_grid)
                    print("=" * 50)
                elif agent_pos and visual_grid:
                    # Goal might be hidden (PO) or reached. Don't auto-terminate.
                    print(f"\n[GriddlyEnv] === Step {self.steps}: Action '{action}' ===")
                    print(f"Level {self.current_level + 1} | Agent@({agent_pos[0]},{agent_pos[1]}) → Goal Unknown/Reached")
                    # level_complete = True # DISABLED: specific user request to keep playing
                else:
                    print(f"[GriddlyEnv] Step {self.steps}: Action='{action}' (grid parse failed)")
                    print(f"Raw game state: {game_state[:500]}...")
        except Exception as e:
            print(f"[GriddlyEnv] Step {self.steps}: Action='{action}' (error: {e})")

        # If level complete (Goal Reached), try to advance or just report done
        if level_complete:
            print(f"\n🎉 [GriddlyEnv] Level {self.current_level + 1} Complete (Goal Reached)!")
            if not self.fixed_level:
                # Only click next level if we are NOT locked to a specific level
                if self.current_level + 1 < self.total_levels:
                    success = await self.click_next_level()
                    if success:
                        print(f"[GriddlyEnv] Advanced to Level {self.current_level + 1}")
                    else:
                        print(f"[GriddlyEnv] Failed to advance to next level")
                else:
                    print(f"🏆 [GriddlyEnv] ALL {self.total_levels} LEVELS COMPLETED!")
            else:
                print(f"[GriddlyEnv] Level locking enabled (fixed_level={self.current_level}), not advancing.")

        # Only take screenshot if requested (to avoid overwhelming CDP)
        screenshot_b64 = None
        if take_screenshot:
            screenshot_b64 = await self.take_screenshot()

        return {
            "observation": screenshot_b64,
            "done": level_complete and (self.current_level + 1 >= self.total_levels),
            "info": {
                "steps": self.steps,
                "action": action,
                "level": self.current_level,
                "level_complete": level_complete,
                "levels_completed": self.levels_completed
            },
        }

    async def save_results(self, output_dir: str = "output"):
        """Save task results."""
        output_path = Path(output_dir) / self.task_id / self.run_id
        output_path.mkdir(parents=True, exist_ok=True)

        # Save trajectory
        trajectory = {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "total_steps": self.steps,
            "actions": self.action_history,
            "rewards": self.reward_history,
            "total_reward": sum(self.reward_history) if self.reward_history else 0,
        }

        with open(output_path / "trajectory.json", "w") as f:
            json.dump(trajectory, f, indent=2)

        # Take final screenshot and save
        screenshot_b64 = await self.take_screenshot()
        screenshot_data = base64.b64decode(screenshot_b64)

        with open(output_path / "final_screenshot.png", "wb") as f:
            f.write(screenshot_data)

        print(f"[GriddlyEnv] Results saved to {output_path}")
        return str(output_path)

    async def calculate_reward(self, pos: tuple, is_goal: bool) -> float:
        """Calculate reward using CDP (ChromiumRL) and intrinsic bonuses."""
        import math
        # 1. Dense Reward (CDP-based)
        dense_reward = 0.0
        try:
            # We assume CDP client has this method or we use raw send
            # Note: We use send() directly if the method is not typed on the client yet
            if hasattr(self.cdp, "chromium_rl_compute_reward"):
                cdp_reward_result = await self.cdp.chromium_rl_compute_reward(
                    current_x=pos[0], current_y=pos[1], is_goal=is_goal
                )
                if cdp_reward_result and "reward" in cdp_reward_result:
                    dense_reward = cdp_reward_result["reward"]
            elif self.cdp:
                res = await self.cdp.send(
                    "ChromiumRL.computeReward",
                    {"currentX": pos[0], "currentY": pos[1], "isGoal": is_goal},
                )
                if res and "result" in res:
                    # Raw CDP returns {result: {reward: ...}} usually, or depends on implementation
                    # Adjusting based on standard CDP patterns if needed, but assuming direct dict for now based on other methods
                    pass

        except Exception:
            pass

        # 2. Exploration Bonus (Intrinsic)
        visits = self.position_visit_count.get(pos, 0)
        exploration_bonus = 1.0 / math.sqrt(visits + 1)
        # Update stats
        self.visited_states.add(pos)
        self.position_visit_count[pos] = visits + 1

        # 3. Step Penalty & Victory
        step_penalty = -0.01
        victory_bonus = 10.0 if is_goal else 0.0

        return dense_reward + exploration_bonus + step_penalty + victory_bonus

    async def cleanup(self):
        """Cleanup resources."""
        if self.cdp:
            try:
                await self.cdp.close()
            except Exception as e:
                print(f"[GriddlyEnv] Warning during cleanup: {e}")

        # Force stop the app to ensure clean state for next run
        try:
            subprocess.run(
                [
                    "docker",
                    "exec",
                    self.android_container,
                    "adb",
                    "-s",
                    "emulator-5554",
                    "shell",
                    "am",
                    "force-stop",
                    "com.wootzapp.web",
                ],
                check=False,  # Don't crash if this fails
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

        print(f"[GriddlyEnv] Cleanup complete")

    async def run(self):
        """Run game with AI agent: setup -> load -> AI plays 20 steps -> save."""
        import math  # For reward calculation

        def print_grid(rows, step_num):
            if not rows:
                return
            print(f"\n[GriddlyEnv] === Map Visualization (Step {step_num}) ===")
            print("   " + " ".join(f"{i % 10}" for i in range(len(rows[0]))))
            for i, row in enumerate(rows):
                display_row = []
                for cell in row:
                    c = cell.strip()
                    if c == "w":
                        display_row.append("█")
                    elif c == ".":
                        display_row.append("·")
                    else:
                        display_row.append(c)
                print(f"{i:2} " + " ".join(display_row))
            print("==========================================\n")

        try:
            await self.setup()
            await self.load_game()

            # Wait extra time for griddly game to fully initialize
            print("[GriddlyEnv] Waiting for game to initialize...")
            await asyncio.sleep(3)

            # Verify we're on the right page
            result = await self.cdp.evaluate("window.location.href")
            current_url = result.get("result", {}).get("value", "unknown")
            print(f"[GriddlyEnv] Current URL: {current_url}")

            # Initialize AI agent
            # ADAPTATION: Use w8_rl.openhands.agent
            from w8_rl.openhands.agent import OpenHandsAgent

            agent = OpenHandsAgent(
                model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
                docker_network=os.environ.get("DOCKER_NETWORK", "ray-swe-rl"),
            )
            
            # Initialize grid-based rewards if enabled
            if self.use_grid_rewards:
                try:
                    print(f"[GriddlyEnv] Loading grid reward rules for game: {self.game_name}")
                    if self.task_dir:
                        reward_yaml = Path(self.task_dir) / "griddly.yaml"
                    else:
                        reward_yaml = Path(f"tasks/{self.task_id}/griddly.yaml")
                    reward_rules = extract_grid_reward_rules_from_yaml(reward_yaml)
                    self._set_grid_reward_pair_rules(reward_rules)
                    success = await load_grid_reward_rules(
                        self.cdp,
                        game_name=self.game_name,
                        custom_rules=reward_rules,
                    )
                    if success:
                        self.grid_reward_enabled = True
                        print("[GriddlyEnv] Grid-based rewards enabled")
                        
                        # Capture initial grid state
                        initial_grid_data = await capture_grid_state(self.cdp)
                        self.last_grid_state = initial_grid_data.get("grid", [])
                        print(f"[GriddlyEnv] Captured initial grid: {len(self.last_grid_state)} rows")
                    else:
                        print("[GriddlyEnv] Failed to load grid rules, using distance-based rewards")
                        self.grid_reward_enabled = False
                except Exception as e:
                    print(f"[GriddlyEnv] Error setting up grid rewards: {e}, falling back to distance-based")
                    self.grid_reward_enabled = False

            actions = ["w", "a", "s", "d"]
            max_steps = int(self.metadata.get("max_steps", self.max_steps))

            print(f"[GriddlyEnv] Starting AI agent (max {max_steps} steps)...")

            # Initial Observation
            # screenshot_b64 = await self.take_screenshot() # Optimization: Not using screenshot
            game_state = await self.get_game_state()
            visual_grid, agent_pos, goal_pos, grid_rows = self._parse_map_to_grid(game_state)

            print_grid(grid_rows, 0)

            if not visual_grid or not agent_pos:
                print("[GriddlyEnv] Failed to get initial state")
                return False

            # Reset ChromiumRL reward state with target
            # Use the method we just added to CDPClient
            if goal_pos:
                if hasattr(self.cdp, "chromium_rl_reset_reward"):
                    await self.cdp.chromium_rl_reset_reward(target_x=goal_pos[0], target_y=goal_pos[1])
                else:
                    # Fallback if method is missing (should not happen now)
                    await self.cdp.send(
                        "ChromiumRL.resetReward", {"targetX": goal_pos[0], "targetY": goal_pos[1]}
                    )

            # Initial distance
            current_dist = (
                abs(goal_pos[0] - agent_pos[0]) + abs(goal_pos[1] - agent_pos[1])
                if goal_pos
                else 0
            )

            # Track state visits (start with initial position)
            current_state = agent_pos
            self.visited_states.add(current_state)
            self.position_visit_count[current_state] = 1
            win_chars = self._metadata_chars("win_chars", [])

            for step in range(max_steps):
                # --- 1. PREPARE PROMPT ---
                agent_col, agent_row = agent_pos
                valid_moves, available_actions_text = self._available_action_text(
                    agent_pos,
                    grid_rows,
                )
                is_dead_end = len(valid_moves) == 1

                # Detect loops
                loop_detected = False
                if not is_dead_end and len(self.recent_moves) >= 8:
                    if self.recent_moves[-4:] == self.recent_moves[-8:-4]:
                        loop_detected = True
                        print("[GriddlyEnv] WARNING: Loop detected in moves!")

                if self.position_visit_count[current_state] > 3:
                    loop_detected = True
                    print(
                        f"[GriddlyEnv] WARNING: Position ({agent_col},{agent_row}) visited {self.position_visit_count[current_state]} times!"
                    )

                loop_warning = (
                    "Warning: you are revisiting the same area. Choose a different useful action if one is available."
                    if loop_detected
                    else ""
                )

                print(
                    f"[GriddlyEnv] Step {step + 1}/{max_steps} | Pos: {agent_pos} | Dist: {current_dist}"
                )

                prompt = self._build_griddly_prompt(
                    visual_grid=visual_grid,
                    agent_pos=agent_pos,
                    grid_rows=grid_rows,
                    step=step + 1,
                    max_steps=max_steps,
                    available_actions_text=available_actions_text,
                    valid_actions=valid_moves,
                    loop_warning=loop_warning,
                )

                # --- 2. GET ACTION ---
                # We use the text-based grid from game-state div, not the screenshot

                try:
                    # Only send text prompt (derived from game-state div) to Gemini
                    response = agent.gemini_model.generate_content([prompt])
                    response_text = response.text if response and hasattr(response, "text") else ""
                    print(f"[GriddlyEnv] Gemini response: {response_text.strip()}")

                    # Parse action
                    action = "w"  # Default
                    direction_word = "up"
                    if response_text:
                        response_lower = response_text.lower().strip()
                        direction_map = {"up": "w", "down": "s", "left": "a", "right": "d"}

                        # Find last occurrence of any direction word
                        last_idx = -1
                        for direction, key in direction_map.items():
                            idx = response_lower.rfind(direction)
                            if idx > last_idx:
                                last_idx = idx
                                action = key
                                direction_word = direction

                    print(f"[GriddlyEnv] Action: {direction_word} ({action})")

                    self.recent_moves.append(direction_word)
                    if len(self.recent_moves) > 20:
                        self.recent_moves = self.recent_moves[-20:]

                except Exception as e:
                    print(f"[GriddlyEnv] Error calling Gemini: {e}")
                    action = "w"

                # --- 3. EXECUTE STEP ---
                # Optimization: Don't take screenshot every step since we use game-state div
                step_result = await self.step(action, take_screenshot=False)

                # Update screenshot for next loop
                if step_result["observation"]:
                    screenshot_b64 = step_result["observation"]

                # --- 4. OBSERVE NEW STATE ---
                new_game_state = await self.get_game_state()
                # print(f"[GriddlyEnv] Game State: {new_game_state}")
                visual_grid, new_agent_pos, new_goal_pos, grid_rows = self._parse_map_to_grid(
                    new_game_state
                )

                print_grid(grid_rows, self.steps)
                metadata_win = self._grid_has_any(grid_rows, win_chars)
                legacy_goal_reached = new_goal_pos is None and not win_chars

                if not new_agent_pos and not metadata_win:
                    print("[GriddlyEnv] Error: Lost agent position")
                    break

                # --- 5. CALCULATE REWARD ---
                # Choose between grid-based or distance-based rewards
                if self.use_grid_rewards and self.grid_reward_enabled:
                    # Grid-based reward (State-Difference Method)
                    try:
                        # Capture current grid state
                        current_grid_data = await capture_grid_state(self.cdp)
                        current_grid = current_grid_data.get("grid", [])
                        
                        if self.last_grid_state and current_grid:
                            # Compute grid diff reward
                            grid_reward = await compute_grid_reward(
                                self.cdp,
                                previous_grid=self.last_grid_state,
                                current_grid=current_grid,
                            )
                            
                            # Still add exploration bonus
                            new_visits = self.position_visit_count.get(new_agent_pos, 0)
                            exploration_bonus = 1.0 / math.sqrt(new_visits + 1)
                            
                            # Step penalty
                            step_penalty = -0.01
                            
                            # Total reward
                            reward = grid_reward + exploration_bonus + step_penalty
                            
                            print(
                                f"[GriddlyEnv] Reward: {reward:.3f} (Grid: {grid_reward:.2f}, Explore: {exploration_bonus:.2f}, Step: {step_penalty})"
                            )
                        else:
                            # First step, no previous grid
                            reward = 0.0
                            print("[GriddlyEnv] First step, no reward computed yet")
                        
                        # Update last grid state
                        self.last_grid_state = current_grid
                        
                    except Exception as e:
                        print(f"[GriddlyEnv] Error computing grid reward: {e}, falling back to distance-based")
                        # Fallback to distance-based
                        if new_goal_pos and new_agent_pos:
                            new_dist = abs(new_goal_pos[0] - new_agent_pos[0]) + abs(
                                new_goal_pos[1] - new_agent_pos[1]
                            )
                            dist_delta = current_dist - new_dist
                        else:
                            dist_delta = 0
                        reward = dist_delta * 0.1 + 1.0 / math.sqrt(self.position_visit_count.get(new_agent_pos, 0) + 1) - 0.01
                else:
                    # Original distance-based reward
                    cdp_reward_result = await self.cdp.chromium_rl_compute_reward(
                        current_x=new_agent_pos[0], current_y=new_agent_pos[1], is_goal=metadata_win
                    )
                    # Fallback to manual calc if CDP fails or returns empty, otherwise use CDP value
                    if cdp_reward_result and "reward" in cdp_reward_result:
                        dense_reward = cdp_reward_result["reward"]
                    else:
                        # Fallback manual calculation
                        if new_goal_pos:
                            new_dist = abs(new_goal_pos[0] - new_agent_pos[0]) + abs(
                                new_goal_pos[1] - new_agent_pos[1]
                            )
                            dist_delta = current_dist - new_dist
                        else:
                            dist_delta = 0
                        dense_reward = dist_delta * 0.1

                    # Intrinsic: 1 / sqrt(visit_count)
                    # We check visits for the *new* state
                    new_visits = self.position_visit_count.get(new_agent_pos, 0)

                    exploration_bonus = 1.0 / math.sqrt(new_visits + 1)

                    # Step Penalty
                    step_penalty = -0.01

                    # Total
                    reward = dense_reward + exploration_bonus + step_penalty

                    print(
                        f"[GriddlyEnv] Reward: {reward:.3f} (Dense[CDP]: {dense_reward:.2f}, Explore: {exploration_bonus:.2f}, Step: {step_penalty})"
                    )

                self.reward_history.append(reward)

                if metadata_win or legacy_goal_reached:
                    print("[GriddlyEnv] Win condition reached! VICTORY!")
                    await self.take_screenshot()
                    break

                # --- 6. UPDATE STATE ---
                agent_pos = new_agent_pos
                goal_pos = new_goal_pos
                # current_dist is no longer needed for manual calc if CDP works, but we keep it for fallback tracking
                if new_goal_pos:
                    current_dist = abs(new_goal_pos[0] - new_agent_pos[0]) + abs(
                        new_goal_pos[1] - new_agent_pos[1]
                    )

                current_state = agent_pos
                self.visited_states.add(current_state)
                self.position_visit_count[current_state] = (
                    self.position_visit_count.get(current_state, 0) + 1
                )

            # Save results
            output_path = await self.save_results()
            print(f"[GriddlyEnv] Task complete! Output: {output_path}")
            return True

        finally:
            await self.cleanup()


# --- OpenSpiel Integration ---

try:
    import pyspiel
    import numpy as np

    OPENSPIEL_AVAILABLE = True
except ImportError:
    OPENSPIEL_AVAILABLE = False
    print("[GriddlyEnv] Warning: pyspiel or numpy not found. OpenSpiel integration disabled.")

if OPENSPIEL_AVAILABLE:
    # Define GameType outside the class for registration
    _GAME_TYPE = pyspiel.GameType(
        short_name="griddly_cdp",
        long_name="Griddly CDP Integration",
        dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
        chance_mode=pyspiel.GameType.ChanceMode.DETERMINISTIC,
        information=pyspiel.GameType.Information.PERFECT_INFORMATION,
        utility=pyspiel.GameType.Utility.GENERAL_SUM,
        reward_model=pyspiel.GameType.RewardModel.REWARDS,
        max_num_players=1,
        min_num_players=1,
        provides_information_state_string=False,
        provides_information_state_tensor=False,
        provides_observation_string=True,
        provides_observation_tensor=True,
        parameter_specification={},
    )

    _GAME_INFO = pyspiel.GameInfo(
        num_distinct_actions=4,  # W, A, S, D
        max_chance_outcomes=0,
        num_players=1,
        min_utility=-100.0,
        max_utility=100.0,
        max_game_length=200,
    )

    class SyncBridge:
        """Synchronous bridge for async GriddlyEnv."""

        def __init__(self, task_id="griddly_game_0001"):
            self.env = GriddlyEnv(task_id=task_id)
            # Create a dedicated loop for this game instance
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            # Run setup synchronously
            self.loop.run_until_complete(self.env.setup())
            self.reset()

        def reset(self):
            self.loop.run_until_complete(self.env.load_game())
            # Wait for the browser to render
            self.loop.run_until_complete(asyncio.sleep(3))

        def step(self, action_char):
            # Run the async step and return the result synchronously
            return self.loop.run_until_complete(self.env.step(action_char, take_screenshot=False))

        def calculate_reward(self, pos, is_goal):
            # Run the async reward calc synchronously
            return self.loop.run_until_complete(self.env.calculate_reward(pos, is_goal))

        def get_state(self):
            # Scrape the DOM synchronously
            state_str = self.loop.run_until_complete(self.env.get_game_state())
            return self.env._parse_map_to_grid(state_str)

        def __del__(self):
            if hasattr(self, "loop") and self.loop.is_running():
                self.loop.close()

    class GriddlyState(pyspiel.State):
        """OpenSpiel State for Griddly."""

        def __init__(self, game, wrapper):
            super().__init__(game)
            self.wrapper = wrapper
            self._game_over = False
            self._current_reward = 0
            self._returns = 0
            # Fetch initial state immediately
            self._refresh_internal_state()

        def _refresh_internal_state(self):
            # Use the wrapper to get the current grid from the browser
            self.visual_grid, self.agent_pos, self.goal_pos, self.grid_rows = (
                self.wrapper.get_state()
            )

            # Check terminal conditions
            if self.goal_pos is None:
                self._game_over = True  # Victory (goal consumed)

        def current_player(self):
            return pyspiel.PlayerId.TERMINAL if self._game_over else 0

        def is_terminal(self):
            return self._game_over

        def returns(self):
            return [self._returns]

        def _legal_actions(self, player):
            return [0, 1, 2, 3]  # W, A, S, D

        def _apply_action(self, action_id):
            # 1. Translate ID to String
            action_map = {0: "w", 1: "a", 2: "s", 3: "d"}
            action_char = action_map[action_id]

            # 2. Execute via Bridge
            self.wrapper.step(action_char)

            # 3. Update State
            self._refresh_internal_state()
            # 4. Calculate Reward using shared logic
            if self.agent_pos:
                reward = self.wrapper.calculate_reward(self.agent_pos, self._game_over)
            else:
                reward = -0.01  # Fallback penalty if state lost

            self._current_reward = reward
            self._returns += reward

        def _action_to_string(self, player, action_id):
            action_map = {0: "w", 1: "a", 2: "s", 3: "d"}
            return action_map[action_id]

        def __str__(self):
            return self.visual_grid if self.visual_grid else "Empty State"

        def _observation_tensor(self, player):
            # Shape: [5, 14, 16] (Channels, Rows, Cols)
            # 0: Empty, 1: Wall, 2: Agent, 3: Trap, 4: Goal
            tensor = np.zeros((5, 14, 16), dtype=np.float32)
            if not self.grid_rows:
                return tensor.flatten().tolist()

            for r, row in enumerate(self.grid_rows):
                if r >= 14:
                    break
                for c, cell in enumerate(row):
                    if c >= 16:
                        break

                    cell = cell.strip()
                    if cell == ".":
                        tensor[0, r, c] = 1.0
                    elif cell == "w":
                        tensor[1, r, c] = 1.0
                    elif cell == "A":
                        tensor[2, r, c] = 1.0
                    elif cell == "t":
                        tensor[3, r, c] = 1.0
                    elif cell == "x":
                        tensor[4, r, c] = 1.0

            return tensor.flatten().tolist()

    class GriddlyObserver:
        """Observer for GriddlyGame."""

        def __init__(self, params):
            self.tensor = None
            self.dict = {}

        def set_from(self, state, player):
            self.tensor = np.array(state._observation_tensor(player), dtype=np.float32)
            self.dict["observation"] = self.tensor

        def string_from(self, state, player):
            return str(state)

    class GriddlyGame(pyspiel.Game):
        """OpenSpiel Game definition for Griddly."""

        def __init__(self, params=None):
            super().__init__(_GAME_TYPE, _GAME_INFO, params or dict())

            # Initialize the Bridge ONCE per Game object
            # Note: In a real multi-threaded/process env, this might need care.
            self.wrapper = SyncBridge()

        def new_initial_state(self):
            # Pass the existing wrapper to the state
            return GriddlyState(self, self.wrapper)

        def make_py_observer(self, iig_obs_type=None, params=None):
            return GriddlyObserver(params)

    # Register the game
    try:
        if "griddly_cdp" not in pyspiel.registered_names():
            pyspiel.register_game(_GAME_TYPE, GriddlyGame)
    except Exception as e:
        print(f"[GriddlyEnv] OpenSpiel registration error: {e}")
