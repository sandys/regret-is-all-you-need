"""
Renderer for Tinker RL integration.

Handles ObsRef ↔ token conversion, parallel to:
- SkyRL's obsref_adapter: ObsRef → ConversationType
- OpenEnv's obsref_adapter: ObsRef → W8RLObservation
"""

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from w8_rl.tinker.types import Action
from w8_rl.env.griddly_action_parser import GriddlyActionParser, GriddlyActionScheme

if TYPE_CHECKING:
    from w8_rl.rollout.messages import ObsRef

logger = logging.getLogger(__name__)

# Default system prompt for Design2Code tasks
DEFAULT_DESIGN2CODE_PROMPT = """You are an expert web developer. Your task is to generate HTML/CSS that
visually matches the reference image as closely as possible.

Output your HTML code wrapped in action tags:
<action>{"type":"submit","content":"<html>...</html>"}</action>

Requirements:
- Generate complete, valid HTML with inline CSS
- Match the visual layout, colors, fonts, and spacing of the reference
- Use semantic HTML elements where appropriate
- Ensure the page is responsive and renders correctly"""

# Universal system prompt template for Griddly games
DEFAULT_GRIDDLY_PROMPT = """You are an intelligent agent playing a grid-based game called {game_name}.

GOAL: {win_condition}
DESCRIPTION: {game_description}

SYMBOLS LEGEND:
{legend_str}

CONTROLS:
{controls_str}

INTERACTION RULES:
- You observe the world as an ASCII grid.
- You must analyze the grid, identify your position, and plan your moves to achieve the goal.
- You must use reasoning before taking an action.

OUTPUT FORMAT:
You must respond with two blocks:
1. <thought>Your analysis of the current state and your plan.</thought>
2. <action>Your chosen command from the CONTROLS list.</action>

Example:
<thought>I am at (1,1). The goal is at (5,5). Path is clear.</thought>
<action>up</action>
"""


class W8RLRenderer:
    """
    Converts between ObsRef (internal W8-RL format) and Tinker tokens.

    Parallel to:
    - SkyRL's obsref_adapter: ObsRef → ConversationType
    - OpenEnv's obsref_adapter: ObsRef → W8RLObservation

    This class handles:
    1. Building chat messages from ObsRef and task payload
    2. Tokenizing messages using Tinker's tokenizer
    3. Decoding action tokens and wrapping in action format
    """

    def __init__(
        self,
        tokenizer: Optional[Any] = None,
        system_prompt: str = DEFAULT_DESIGN2CODE_PROMPT,
        action_end_token: str = "</action>",
    ):
        """
        Initialize the renderer.

        Args:
            tokenizer: Tinker tokenizer (or compatible HuggingFace tokenizer)
                       Can be None for testing without tokenization.
            system_prompt: System prompt for the model
            action_end_token: Token sequence that ends an action
        """
        self._tokenizer = tokenizer
        self._system_prompt = system_prompt
        self._action_end = action_end_token

    def obsref_to_observation(
        self,
        obs_ref: "ObsRef",
        task_payload: Dict[str, Any],
    ) -> Any:
        """
        Convert ObsRef → tokenized Observation (tinker.ModelInput).

        Builds prompt from:
        - System prompt (task description)
        - Current state (URL, signals)
        - Reference image (for Design2Code)

        Args:
            obs_ref: Observation reference from EnvActor
            task_payload: Task configuration (includes reference_image, etc.)

        Returns:
            tinker.ModelInput with tokenized prompt, or dict for testing
        """
        messages = self._build_messages(obs_ref, task_payload)

        if self._tokenizer is not None:
            # Full tokenization path (requires tinker)
            tokens = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )

            # Try to create tinker.ModelInput if available
            try:
                import tinker

                return tinker.ModelInput(chunks=[tinker.EncodedTextChunk(tokens=tokens)])
            except ImportError:
                # Fall back to returning tokens directly
                return {"tokens": tokens, "messages": messages}
        else:
            # Mock path for testing without tokenizer
            return {"mock_tokens": True, "messages": messages}

    def tokens_to_action(self, tokens: Action) -> str:
        """
        Decode token sequence and wrap in action format.

        CRITICAL: Must emit <action>{"type":"submit",...}</action> for Design2Code
        or simple strings for Griddly.

        Args:
            tokens: Token IDs from sampler

        Returns:
            Action string.
        """
        if self._tokenizer is not None:
            raw_text = self._tokenizer.decode(tokens, skip_special_tokens=True)
        else:
            # Mock path for testing - convert tokens to string
            raw_text = str(tokens)

        # Strip whitespace
        raw_text = raw_text.strip()

        # Handle explicit <action> tags if present
        if "<action>" in raw_text and "</action>" in raw_text:
            import re

            match = re.search(r"<action>(.*?)</action>", raw_text, re.DOTALL)
            if match:
                action_content = match.group(1).strip()
                # If it looks like Design2Code JSON, return as-is (wrapped)
                if action_content.startswith("{") and '"type"' in action_content:
                    return f"<action>{action_content}</action>"
                # Otherwise return the raw content (for Griddly)
                return f"<action>{action_content}</action>"

        # Fallback if no tags but it's already JSON
        if raw_text.startswith("{") and '"type"' in raw_text:
            return f"<action>{raw_text}</action>"

        # Default for non-tagged, non-JSON output (Assume Griddly simple action)
        # Note: In a production setting, we might want to differentiate by task_type here,
        # but the tag-based approach above is more robust.
        return f"<action>{raw_text}</action>"

    def _build_messages(
        self,
        obs_ref: "ObsRef",
        task_payload: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Build chat messages from ObsRef (like obsref_to_conversation).

        Detects task type and builds appropriate prompt:
        - SWE-bench: Bug description + fix instructions
        - Design2Code: Reference image + HTML generation

        Args:
            obs_ref: Observation reference from EnvActor
            task_payload: Task configuration

        Returns:
            List of chat messages for the model
        """
        task_type = task_payload.get("task_type", "design2code")
        messages = []

<<<<<<< HEAD
        if task_type == "griddly":
            # --- Dynamic Griddly Prompt Construction ---
            game_name = task_payload.get("game_name", "Griddly Game")
            game_description = task_payload.get("game_description", "Play the game.")
            win_condition = task_payload.get("win_condition", "Reach the goal.")
=======
        # Detect task type
        task_type = task_payload.get("task_type", "")
        is_swebench = (
            task_type == "swe-bench"
            or task_payload.get("test_patch")
            or task_payload.get("repo")
        )
        is_design2code = (
            task_type == "design2code"
            or task_payload.get("reference_image")
        )

        # Select appropriate system prompt
        if is_swebench:
            system_content = DEFAULT_SWEBENCH_PROMPT
        elif is_design2code:
            system_content = self._system_prompt
        else:
            # Default to design2code prompt for backward compatibility
            system_content = self._system_prompt

        # Add problem statement
        problem_statement = task_payload.get("problem_statement", "")
        if problem_statement:
            system_content = f"{system_content}\n\nProblem:\n{problem_statement}"
>>>>>>> 6eeacbf (intermediate)

            # Format Legend
            legend = task_payload.get("legend", {})
            legend_lines = [f"- '{char}' = {name}" for char, name in legend.items()]
            legend_str = "\n".join(legend_lines) if legend_lines else "No legend provided."

            # Format Controls - Use intelligent YAML-based parsing
            task_dir = task_payload.get("task_dir")
            controls_str = "Standard WASD for cardinal movement."
            
            if task_dir:
                yaml_path = Path(task_dir) / "griddly.yaml"
                if yaml_path.exists():
                    try:
                        parser = GriddlyActionParser(str(yaml_path))
                        
                        # Generate control description based on detected scheme
                        if parser.action_scheme == GriddlyActionScheme.ORIENTED:
                            controls_str = """ORIENTED MOVEMENT (Rotation-based):
- W or 2: Move forward in current direction
- A or 1: Rotate/turn left
- D or 3: Rotate/turn right
- S or 4: Move backward (if available)

Your avatar has an orientation. Rotating changes which direction is 'forward'."""
                        
                        elif parser.action_scheme == GriddlyActionScheme.CARDINAL:
                            controls_str = """CARDINAL MOVEMENT (Grid-based):
- W or 2: Move up
- A or 1: Move left
- S or 4: Move down
- D or 3: Move right

<<<<<<< HEAD
Simple 4-direction grid movement. No rotation."""
                        
                        else:
                            controls_str = parser.get_control_description()
                        
                        logger.info(f"Using {parser.action_scheme} control scheme for {game_name}")
                    except Exception as e:
                        logger.warning(f"Failed to parse YAML for controls: {e}")

            system_content = DEFAULT_GRIDDLY_PROMPT.format(
                game_name=game_name,
                game_description=game_description,
                win_condition=win_condition,
                legend_str=legend_str,
                controls_str=controls_str,
            )
            messages.append({"role": "system", "content": system_content})
=======
        if is_swebench:
            # SWE-bench specific fields
            repo = task_payload.get("repo", "")
            if repo:
                user_content_parts.append(f"Repository: {repo}")

            fail_to_pass = task_payload.get("fail_to_pass", [])
            if fail_to_pass:
                if isinstance(fail_to_pass, str):
                    user_content_parts.append(f"Tests to fix: {fail_to_pass}")
                else:
                    user_content_parts.append(f"Tests to fix: {', '.join(fail_to_pass[:5])}")

            # Add task prompt
            user_content_parts.append(
                "Analyze the bug and generate a git diff patch that fixes it. "
                "Wrap your output in action tags."
            )

        elif is_design2code:
            # Add reference image for Design2Code
            reference_image = task_payload.get("reference_image")
            if reference_image:
                image_content = self._load_image_content(reference_image)
                if image_content:
                    user_content_parts.append(image_content)
                else:
                    user_content_parts.append(f"[Reference image: {reference_image}]")

            # Add task prompt
            user_content_parts.append(
                "Generate HTML/CSS that matches the reference image. "
                "Wrap your output in action tags."
            )

        else:
            # Generic prompt
            user_content_parts.append(
                "Complete the task as described. "
                "Wrap your output in action tags."
            )
>>>>>>> 6eeacbf (intermediate)

            signals = obs_ref.signals
            visual_grid = signals.get("visual_grid", "No grid available")
            agent_pos = signals.get("agent_pos", "unknown")
            goal_pos = signals.get("goal_pos", "unknown")
            step = signals.get("step", 0)
            max_steps = signals.get("max_steps", 100)

            user_content_parts = []
            user_content_parts.append(f"Step {step}/{max_steps}")
            user_content_parts.append(f"CURRENT GRID MAP:\n{visual_grid}")
            user_content_parts.append(f"Your position: {agent_pos}")
            user_content_parts.append(f"Goal position: {goal_pos}")

            # Add screenshot if available
            # OPTIMIZATION: Disabled for Griddly to rely on text-based grid
            # if obs_ref.screenshot_path:
            #      image_content = self._load_image_content(obs_ref.screenshot_path)
            #      if image_content:
            #          user_content_parts.append(image_content)

            user_content_parts.append(
                "Think about the map and your rules, then output your next action."
            )
            messages.append({"role": "user", "content": "\n\n".join(user_content_parts)})

        else:
            # --- Design2Code Prompt Construction (Default) ---
            system_content = self._system_prompt
            problem_statement = task_payload.get("problem_statement", "")
            if problem_statement:
                system_content = f"{system_content}\n\nTask:\n{problem_statement}"

            messages.append({"role": "system", "content": system_content})

            # User message with observation
            user_content_parts = []

            # Add current state info
            if obs_ref.url:
                user_content_parts.append(f"Current URL: {obs_ref.url}")

            # Add reference image for Design2Code
            reference_image = task_payload.get("reference_image")
            if reference_image:
                image_content = self._load_image_content(reference_image)
                if image_content:
                    user_content_parts.append(image_content)
                else:
                    user_content_parts.append(f"[Reference image: {reference_image}]")

            # Add task prompt
            user_content_parts.append(
                "Generate HTML/CSS that matches the reference image. "
                "Wrap your output in action tags."
            )

            messages.append({"role": "user", "content": "\n\n".join(user_content_parts)})

        return messages

    def _load_image_content(self, image_path: str) -> Optional[str]:
        """
        Load image content for inclusion in prompt.

        For multimodal models, this returns a base64-encoded data URL.
        For text-only models, returns None and falls back to path reference.

        Args:
            image_path: Path to the image file

        Returns:
            Base64 data URL string or None if loading fails
        """
        if os.environ.get("W8RL_D2C_INLINE_IMAGES", "0").strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return None

        path = Path(image_path)
        if not path.exists():
            logger.warning(f"Reference image not found: {image_path}")
            return None

        try:
            with open(path, "rb") as f:
                image_data = f.read()

            # Determine MIME type
            suffix = path.suffix.lower()
            mime_types = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".gif": "image/gif",
                ".webp": "image/webp",
            }
            mime_type = mime_types.get(suffix, "image/png")

            # Encode as base64 data URL
            b64_data = base64.b64encode(image_data).decode("utf-8")
            return f"data:{mime_type};base64,{b64_data}"

        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None

    def _observation_content(self, obs_ref: "ObsRef") -> str:
        """
        Build observation content string from ObsRef.

        Args:
            obs_ref: Observation reference

        Returns:
            Formatted observation content
        """
        parts = []

        if obs_ref.url:
            parts.append(f"URL: {obs_ref.url}")

        if obs_ref.signals:
            # Include relevant signals (e.g., ChromiumRL metrics)
            signals_str = ", ".join(
                f"{k}={v}" for k, v in obs_ref.signals.items() if not k.startswith("_")
            )
            if signals_str:
                parts.append(f"Signals: {signals_str}")

        if obs_ref.screenshot_path:
            parts.append(f"Screenshot: {obs_ref.screenshot_path}")

        return "\n".join(parts) if parts else "Initial observation"
