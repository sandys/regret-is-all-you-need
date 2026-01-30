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

DEFAULT_GRIDDLY_PROMPT = """You are an AI agent playing a maze game.
Navigate to the goal 'x'.

Output your move wrapped in action tags:
<action>up</action>
Valid moves: up, down, left, right.

STRATEGY:
1. SCAN THE MAP: Look at the 'GRID MAP'.
2. PLAN AHEAD: If a direct path is blocked, move AWAY from the goal to go around it.
3. AVOID LOOPS: Don't visit the same state repeatedly.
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

        CRITICAL: Must emit <action>{"type":"submit",...}</action> format.
        EnvActor only understands specific action formats. Invalid format
        results in NOOP and episode failure.

        Args:
            tokens: Token IDs from sampler

        Returns:
            Action string in format: <action>{"type":"submit","content":"..."}</action>
        """
        if self._tokenizer is not None:
            raw_text = self._tokenizer.decode(tokens, skip_special_tokens=True)
        else:
            # Mock path for testing - convert tokens to string
            raw_text = str(tokens)

        # Strip whitespace
        raw_text = raw_text.strip()

        # If already wrapped in action tags, return as-is
        if raw_text.startswith("<action>") and raw_text.endswith("</action>"):
            return raw_text

        # If it starts with action tag but is malformed, try to extract
        if raw_text.startswith("<action>"):
            # Already has opening tag, just ensure closing
            if not raw_text.endswith("</action>"):
                raw_text = raw_text + "</action>"
            return raw_text

        # Try to parse as JSON first (model might output raw JSON)
        if raw_text.startswith("{"):
            try:
                data = json.loads(raw_text)
                # If it's already a valid action dict, wrap it
                if "type" in data:
                    return f"<action>{json.dumps(data)}</action>"
            except json.JSONDecodeError:
                pass

        # Default: wrap as submit action (Design2Code)
        # The content is the raw generated text (assumed to be HTML)
        payload = {"type": "submit", "content": raw_text}
        return f"<action>{json.dumps(payload)}</action>"

    def _build_messages(
        self,
        obs_ref: "ObsRef",
        task_payload: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Build chat messages from ObsRef (like obsref_to_conversation).

        Args:
            obs_ref: Observation reference from EnvActor
            task_payload: Task configuration

        Returns:
            List of chat messages for the model
        """
        task_type = task_payload.get("task_type", "design2code")
        messages = []

        if task_type == "griddly":
            # --- Griddly Prompt Construction ---
            system_content = DEFAULT_GRIDDLY_PROMPT
            messages.append({"role": "system", "content": system_content})

            signals = obs_ref.signals
            visual_grid = signals.get("visual_grid", "No grid available")
            agent_pos = signals.get("agent_pos", (0, 0))
            goal_pos = signals.get("goal_pos", (0, 0))
            step = signals.get("step", 0)
            max_steps = signals.get("max_steps", 100)
            valid_moves = signals.get("valid_moves", [])
            visited_count = signals.get("visited_states_count", 0)
            
            user_content_parts = []
            user_content_parts.append(f"Step {step}/{max_steps}")
            user_content_parts.append(f"GRID MAP:\n{visual_grid}")
            user_content_parts.append(f"Your position: {agent_pos}")
            user_content_parts.append(f"Goal position: {goal_pos}")
            user_content_parts.append(f"Visited states: {visited_count}")
            user_content_parts.append(f"Valid moves: {', '.join(valid_moves)}")
            
            # Add screenshot if available
            if obs_ref.screenshot_path:
                 image_content = self._load_image_content(obs_ref.screenshot_path)
                 if image_content:
                     user_content_parts.append(image_content)

            user_content_parts.append("Respond with <action>move</action> (e.g., <action>up</action>)")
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
