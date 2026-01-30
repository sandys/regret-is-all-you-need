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


class GriddlyEnv:
    """Environment for Griddly maze game using CDP."""

    def __init__(self, task_id: str, cdp_url: Optional[str] = None):
        self.task_id = task_id
        self.android_container = os.environ.get("ANDROID_CONTAINER", "android-world")

        # CDP URL - use android-world hostname for Docker network
        if cdp_url is None:
            cdp_url = os.environ.get("CDP_URL", "http://android-world:9224")
        # Convert http to ws for WebSocket
        self.cdp_url = cdp_url.replace("http://", "ws://").replace("https://", "wss://")

        # Load metadata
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

    async def setup(self):
        """Setup CDP connection and push game config."""
        print(f"[GriddlyEnv] Setting up task {self.task_id}")

        # 1. Push griddly.yaml via ADB (CDP can't do this)
        await asyncio.to_thread(self._push_game_config)

        # 2. Connect to CDP with retry logic
        print(f"[GriddlyEnv] Connecting to CDP at {self.cdp_url}...")
        max_retries = 3
        retry_delay = 5

        for attempt in range(max_retries):
            try:
                self.cdp = CDPClient(ws_url=self.cdp_url)

                # Wait for CDP to be ready
                ready = await self.cdp.wait_for_ready(timeout=30)
                if not ready:
                    raise RuntimeError(f"CDP not ready at {self.cdp_url} after 30s")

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
        """Push griddly.yaml to emulator (blocking call)."""
        task_dir = Path(f"tasks/{self.task_id}")
        yaml_file = task_dir / "griddly.yaml"

        if not yaml_file.exists():
            print(f"[GriddlyEnv] Warning: {yaml_file} not found, skipping push")
            return

        # Copy to container
        subprocess.run(
            ["docker", "cp", str(yaml_file), f"{self.android_container}:/tmp/griddly.yaml"],
            check=True,
        )

        # Create directory on emulator
        dest_dir = "/storage/emulated/0/Android/data/com.wootzapp.web/files/griddly"
        subprocess.run(
            [
                "docker",
                "exec",
                self.android_container,
                "adb",
                "-s",
                "emulator-5554",
                "shell",
                "mkdir",
                "-p",
                dest_dir,
            ],
            check=True,
        )

        # Push to emulator
        subprocess.run(
            [
                "docker",
                "exec",
                self.android_container,
                "adb",
                "-s",
                "emulator-5554",
                "push",
                "/tmp/griddly.yaml",
                f"{dest_dir}/griddly.yaml",
            ],
            check=True,
        )

        print(f"[GriddlyEnv] Pushed griddly.yaml to {dest_dir}")

    async def load_game(self, wait_time: float = 5.0):
        """Load wootzapp://wootz-griddly using CDP navigate."""
        if self.cdp is None:
            raise RuntimeError("CDP client not initialized")

        print(f"[GriddlyEnv] Navigating to {self.game_url}")

        # Navigate using CDP directly
        await self.cdp.navigate(self.game_url, wait_time=wait_time)

        print("[GriddlyEnv] Game loaded (CDP navigate)")

    async def take_screenshot(self) -> str:
        """Take screenshot via CDP and return base64 data."""
        screenshot_b64 = await self.cdp.capture_screenshot(format="png")
        return screenshot_b64

    async def get_game_state(self) -> str:
        """Get game state from DOM (div#game-state)."""
        try:
            result = await self.cdp.evaluate("""
                (function() {
                    const gameStateDiv = document.getElementById('game-state');
                    return gameStateDiv ? gameStateDiv.textContent : '';
                })()
            """)

            game_state = result.get("result", {}).get("value", "")
            if not game_state:
                print("[GriddlyEnv] Warning: game-state div is empty or not found")
            return game_state.strip()
        except Exception as e:
            print(f"[GriddlyEnv] Error getting game state: {e}")
            return ""

    def _parse_map_to_grid(self, game_state: str) -> tuple:
        """Parse game state map into visual grid and extract key info."""
        import re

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

        # Extract goal position
        goal_match = re.search(r"Goals: \[\((\d+),(\d+)\)\]", game_state)
        goal_pos = (int(goal_match.group(1)), int(goal_match.group(2))) if goal_match else None

        # Format as visual grid with row/col numbers
        grid_lines = []
        grid_lines.append("   " + "".join(f"{i:2}" for i in range(len(rows[0]))))
        for i, row in enumerate(rows):
            row_display = "".join(f" {cell}" for cell in row)
            grid_lines.append(f"{i:2}{row_display}")

        visual_grid = "\n".join(grid_lines)

        return visual_grid, agent_pos, goal_pos, rows

    async def press_key(self, key: str):
        """Press a key using ADB input keyevent."""
        # ADB keycodes for WASD
        keycode_map = {
            "w": 51,  # KEYCODE_W
            "a": 29,  # KEYCODE_A
            "s": 47,  # KEYCODE_S
            "d": 32,  # KEYCODE_D
        }

        if key.lower() not in keycode_map:
            raise ValueError(f"Invalid key: {key}. Must be one of {list(keycode_map.keys())}")

        keycode = keycode_map[key.lower()]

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

    async def step(self, action: str, take_screenshot: bool = True) -> Dict[str, Any]:
        """Execute action and return observation."""
        await self.press_key(action)
        self.steps += 1
        self.action_history.append(action)

        # Only take screenshot if requested (to avoid overwhelming CDP)
        screenshot_b64 = None
        if take_screenshot:
            screenshot_b64 = await self.take_screenshot()

        return {
            "observation": screenshot_b64,
            "done": False,
            "info": {"steps": self.steps, "action": action},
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
                 res = await self.cdp.send("ChromiumRL.computeReward", 
                                           {"currentX": pos[0], "currentY": pos[1], "isGoal": is_goal})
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
            await self.cdp.close()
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
                    elif c == "A":
                        display_row.append("A")
                    elif c == "x":
                        display_row.append("X")
                    elif c == "t":
                        display_row.append("!")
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

            actions = ["w", "a", "s", "d"]
            max_steps = 100

            print(f"[GriddlyEnv] Starting AI agent (max {max_steps} steps)...")

            # Initial Observation
            screenshot_b64 = await self.take_screenshot()
            game_state = await self.get_game_state()
            visual_grid, agent_pos, goal_pos, grid_rows = self._parse_map_to_grid(game_state)

            print_grid(grid_rows, 0)

            if not visual_grid or not agent_pos or not goal_pos:
                print("[GriddlyEnv] Failed to get initial state")
                return False

            # Reset ChromiumRL reward state with target
            # Use the method we just added to CDPClient
            if hasattr(self.cdp, "chromium_rl_reset_reward"):
                await self.cdp.chromium_rl_reset_reward(target_x=goal_pos[0], target_y=goal_pos[1])
            else:
                # Fallback if method is missing (should not happen now)
                await self.cdp.send(
                    "ChromiumRL.resetReward", {"targetX": goal_pos[0], "targetY": goal_pos[1]}
                )

            # Initial distance
            current_dist = abs(goal_pos[0] - agent_pos[0]) + abs(goal_pos[1] - agent_pos[1])

            # Track state visits (start with initial position)
            current_state = agent_pos
            self.visited_states.add(current_state)
            self.position_visit_count[current_state] = 1

            for step in range(max_steps):
                # --- 1. PREPARE PROMPT ---
                agent_col, agent_row = agent_pos

                adjacent_cells = {
                    "up": grid_rows[agent_row - 1][agent_col] if agent_row > 0 else "w",
                    "down": grid_rows[agent_row + 1][agent_col]
                    if agent_row < len(grid_rows) - 1
                    else "w",
                    "left": grid_rows[agent_row][agent_col - 1] if agent_col > 0 else "w",
                    "right": grid_rows[agent_row][agent_col + 1]
                    if agent_col < len(grid_rows[0]) - 1
                    else "w",
                }

                valid_moves = [d for d, cell in adjacent_cells.items() if cell in [".", "x"]]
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

                # Build distance info
                distance_info = []

                for direction, cell in adjacent_cells.items():
                    if cell == "." or cell == "x":
                        if direction == "up":
                            new_pos = (agent_col, agent_row - 1)
                        elif direction == "down":
                            new_pos = (agent_col, agent_row + 1)
                        elif direction == "left":
                            new_pos = (agent_col - 1, agent_row)
                        else:
                            new_pos = (agent_col + 1, agent_row)

                        dist = abs(goal_pos[0] - new_pos[0]) + abs(goal_pos[1] - new_pos[1])
                        delta = dist - current_dist
                        sign = "↓" if delta < 0 else ("→" if delta == 0 else "↑")

                        visit_count = self.position_visit_count.get(new_pos, 0)
                        is_new = visit_count == 0

                        state_marker = ""
                        if is_new:
                            state_marker = " [NEW PATH]"
                        elif visit_count > 0:
                            state_marker = f" [visited {visit_count}x]"

                        distance_info.append(
                            f"- {direction.upper()}: '{cell}' -> distance {dist} {sign}{delta}{state_marker}"
                        )
                    else:
                        distance_info.append(f"- {direction.upper()}: '{cell}' (blocked)")

                distance_text = "\\n".join(distance_info)

                dead_end_note = (
                    "\\n⚠️ DEAD END: Only 1 exit available. You must backtrack.\\n"
                    if is_dead_end
                    else ""
                )
                loop_warning = (
                    "\\n⛔ WARNING: You are in a LOOP! Visited this area too many times. Try a DIFFERENT unexplored path!\\n"
                    if loop_detected
                    else ""
                )

                print(
                    f"[GriddlyEnv] Step {step + 1}/{max_steps} | Pos: {agent_pos} | Dist: {current_dist}"
                )

                prompt = (
                    "GRIDDLY MAZE GAME - Navigate to goal 'x'\\n"
                    f"GRID MAP (rows are numbered, columns are numbered):\\n{visual_grid}\\n"
                    "YOUR STATUS:\\n"
                    f"- Your position: column {agent_col}, row {agent_row} (marked as 'A')\\n"
                    f"- Goal position: column {goal_pos[0]}, row {goal_pos[1]} (marked as 'x')\\n"
                    f"- Current distance to goal: {current_dist} steps\\n"
                    f"- Unique states explored: {len(self.visited_states)}\\n"
                    f"- Valid moves available: {len(valid_moves)}\\n"
                    f"- Recent moves: {' -> '.join(self.recent_moves[-6:]) if self.recent_moves else 'none'}\\n"
                    f"{dead_end_note}{loop_warning}\\n"
                    "ADJACENT CELLS & DISTANCES:\\n"
                    f"{distance_text}\\n"
                    "SYMBOL MEANINGS:\\n"
                    "- 'A' = YOU (your current position)\\n"
                    "- 'x' = GOAL (reach this to WIN)\\n"
                    "- '.' = EMPTY (you CAN move here)\\n"
                    "- 'w' = WALL (you CANNOT move here)\\n"
                    "- 't' = TRAP (you CANNOT move here - instant death)\\n"
                    "STATE MARKERS:\\n"
                    "- [NEW PATH] = Cell never visited before (EXPLORE THIS!)\\n"
                    "- [visited Nx] = Cell visited N times already (AVOID if possible)\\n"
                    "STRATEGY (Global Pathfinding):\\n"
                    "1. SCAN THE MAP: Look at the 'GRID MAP' first! Is there a wall blocking the direct path?\\n"
                    "2. PLAN AHEAD: If a direct path is blocked, you MUST move AWAY from the goal to go around it.\\n"
                    "3. IGNORE DISTANCE IF NEEDED: Do not blindly pick the move with the lowest distance if it leads into a trap or dead end.\\n"
                    "4. AVOID LOOPS: If loop warning shown, pick a [NEW PATH] direction.\\n"
                    "5. PREFER NEW PATHS: Explore cells marked [NEW PATH] to find the true route.\\n"
                    "TASK:\\n"
                    "Analyze the GRID MAP to find the valid route to 'x'.\\n"
                    "Then check the 'ADJACENT CELLS' to make the first move on that route.\\n"
                    "- If the direct path is blocked by 'w' or 't', choose a move that goes AROUND the obstacle, even if distance increases.\\n"
                    "- If dead end, take the only available exit.\\n"
                    "Respond with ONLY ONE WORD: up, down, left, or right\\n"
                    "Your move:"
                )

                # --- 2. GET ACTION ---
                from vertexai.generative_models import Image, Part

                screenshot_data_bytes = base64.b64decode(screenshot_b64)
                image_part = Image.from_bytes(screenshot_data_bytes)

                try:
                    response = agent.gemini_model.generate_content([prompt, image_part])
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
                # Take screenshot every step to avoid stale visual state!
                step_result = await self.step(action, take_screenshot=True)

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

                # Check for Victory (Goal disappeared)
                if new_goal_pos is None:
                    print("[GriddlyEnv] Goal reached! VICTORY!")
                    await self.take_screenshot()

                    # Victory Reward: +10.0
                    final_reward = 10.0
                    self.reward_history.append(final_reward)
                    print(f"[GriddlyEnv] Final Reward: {final_reward}")
                    break

                if not new_agent_pos:
                    print("[GriddlyEnv] Error: Lost agent position")
                    break

                # --- 5. CALCULATE REWARD ---
                # Dense: Use ChromiumRL (CDP) for optimized distance/potential calculation
                # We assume ChromiumRL handles the potential-based shaping internally
                cdp_reward_result = await self.cdp.chromium_rl_compute_reward(
                    current_x=new_agent_pos[0], current_y=new_agent_pos[1], is_goal=False
                )
                # Fallback to manual calc if CDP fails or returns empty, otherwise use CDP value
                if cdp_reward_result and "reward" in cdp_reward_result:
                    dense_reward = cdp_reward_result["reward"]
                else:
                    # Fallback manual calculation
                    new_dist = abs(new_goal_pos[0] - new_agent_pos[0]) + abs(
                        new_goal_pos[1] - new_agent_pos[1]
                    )
                    dist_delta = current_dist - new_dist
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

                # --- 6. UPDATE STATE ---
                agent_pos = new_agent_pos
                goal_pos = new_goal_pos
                # current_dist is no longer needed for manual calc if CDP works, but we keep it for fallback tracking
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
        parameter_specification={}
    )
    
    _GAME_INFO = pyspiel.GameInfo(
        num_distinct_actions=4, # W, A, S, D
        max_chance_outcomes=0,
        num_players=1,
        min_utility=-100.0, max_utility=100.0,
        max_game_length=200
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
            if hasattr(self, 'loop') and self.loop.is_running():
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
            self.visual_grid, self.agent_pos, self.goal_pos, self.grid_rows = self.wrapper.get_state()
            
            # Check terminal conditions
            if self.goal_pos is None:
                self._game_over = True # Victory (goal consumed)

        def current_player(self):
            return pyspiel.PlayerId.TERMINAL if self._game_over else 0

        def _legal_actions(self, player):
            return [0, 1, 2, 3] # W, A, S, D

        def _apply_action(self, action_id):
            # 1. Translate ID to String
            action_map = {0: 'w', 1: 'a', 2: 's', 3: 'd'}
            action_char = action_map[action_id]

            # 2. Execute via Bridge
            self.wrapper.step(action_char)

            # 3. Update State
            self._refresh_internal_state()
            
            # 4. Calculate Reward using shared logic
            if self.agent_pos:
                reward = self.wrapper.calculate_reward(self.agent_pos, self._game_over)
            else:
                reward = -0.01 # Fallback penalty if state lost
            
            self._current_reward = reward
            self._returns += reward

        def _action_to_string(self, player, action_id):
            action_map = {0: 'w', 1: 'a', 2: 's', 3: 'd'}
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
                if r >= 14: break
                for c, cell in enumerate(row):
                    if c >= 16: break
                    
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

    # Register the game
    try:
        if "griddly_cdp" not in pyspiel.registered_names():
            pyspiel.register_game(_GAME_TYPE, GriddlyGame)
    except Exception as e:
        print(f"[GriddlyEnv] OpenSpiel registration error: {e}")
