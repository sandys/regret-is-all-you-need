"""
ObsRef adapter for SkyRL interface.

Converts internal ObsRef to ConversationType (OpenAI-style messages).

Per CODEX-RAY-SERVE.md:
- ObsRef is the canonical internal observation type
- SkyRL uses ConversationType = List[Message]
- Must preserve ObsRef fields in metadata
"""

import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from w8_rl.rollout.messages import ObsRef
from w8_rl.skyrl.env.base_text_env import ConversationType, Message

logger = logging.getLogger(__name__)


def obsref_to_conversation(
    obs_ref: ObsRef,
    task_description: Optional[str] = None,
    include_screenshot: bool = False,
    role: str = "user",
) -> ConversationType:
    """
    Convert ObsRef to ConversationType (OpenAI-style messages).

    Args:
        obs_ref: Internal observation reference
        task_description: Optional task description to include
        include_screenshot: Whether to include screenshot info
        role: Message role ("user", "assistant", "system")

    Returns:
        ConversationType (List[Message]) for SkyRL
    """
    messages: ConversationType = []

    # Build observation content
    content_parts = []

    # Include task description if provided
    if task_description:
        content_parts.append(f"Task: {task_description}")
        content_parts.append("")  # blank line

    # Current state
    content_parts.append("Current state:")

    if obs_ref.url:
        content_parts.append(f"- URL: {obs_ref.url}")

    content_parts.append(f"- Step: {obs_ref.step_id}")

    # Signals summary
    if obs_ref.signals:
        signals_str = _format_signals_for_conversation(obs_ref.signals)
        if signals_str:
            content_parts.append(f"- Signals: {signals_str}")

    # Screenshot reference
    if include_screenshot and obs_ref.screenshot_path:
        content_parts.append(f"- Screenshot: {obs_ref.screenshot_path}")

    content = "\n".join(content_parts)

    # Create message
    message: Message = {
        "role": role,
        "content": content,
    }

    messages.append(message)

    return messages


def obsref_to_assistant_response(
    obs_ref: ObsRef,
    action_taken: Optional[str] = None,
    reward: float = 0.0,
    done: bool = False,
) -> ConversationType:
    """
    Convert ObsRef to assistant response format.

    Used to format the result of an action as an assistant message.

    Args:
        obs_ref: Observation after action
        action_taken: The action that was executed
        reward: Reward received
        done: Whether episode ended

    Returns:
        ConversationType with result message
    """
    messages: ConversationType = []

    content_parts = []

    if action_taken:
        content_parts.append(f"Action executed: {action_taken}")
        content_parts.append("")

    content_parts.append("Result:")
    if obs_ref.url:
        content_parts.append(f"- Current URL: {obs_ref.url}")

    content_parts.append(f"- Reward: {reward:.4f}")

    if done:
        content_parts.append("- Episode completed")

    content = "\n".join(content_parts)

    message: Message = {
        "role": "assistant",
        "content": content,
    }

    messages.append(message)

    return messages


def conversation_to_obsref_metadata(
    conversation: ConversationType,
) -> Dict[str, Any]:
    """
    Extract ObsRef metadata from conversation if present.

    Used when receiving conversations from external sources.

    Args:
        conversation: ConversationType messages

    Returns:
        Dict with extracted metadata
    """
    metadata: Dict[str, Any] = {}

    for msg in conversation:
        content = msg.get("content", "")

        # Try to extract URL
        if "URL:" in content:
            for line in content.split("\n"):
                if "URL:" in line:
                    url = line.split("URL:")[-1].strip()
                    metadata["url"] = url
                    break

        # Try to extract step
        if "Step:" in content:
            for line in content.split("\n"):
                if "Step:" in line:
                    try:
                        step_str = line.split("Step:")[-1].strip()
                        metadata["step_id"] = int(step_str)
                    except ValueError:
                        pass
                    break

    return metadata


def _format_signals_for_conversation(signals: Dict[str, Any]) -> str:
    """Format signals dict for conversation content."""
    if not signals:
        return ""

    parts = []

    # Layout timing
    if "layout_duration_ms" in signals:
        parts.append(f"layout={signals['layout_duration_ms']}ms")

    # CLS
    if "cls_score" in signals:
        parts.append(f"CLS={signals['cls_score']:.3f}")

    # DOM hash (progress indicator)
    if "dom_hash" in signals:
        parts.append(f"dom={signals['dom_hash'][:8]}")

    return ", ".join(parts) if parts else ""


def create_system_prompt(
    task_id: str,
    task_description: Optional[str] = None,
    max_steps: int = 30,
    task_type: Optional[str] = None,
) -> Message:
    """
    Create system prompt for SkyRL conversation.

    Args:
        task_id: Task identifier
        task_description: Optional detailed task description
        max_steps: Maximum steps allowed

    Returns:
        System message for conversation
    """
    content_parts = [
        f"You are an AI assistant helping with task: {task_id}",
        "",
        "You can interact with a web browser to complete the task.",
        "Available actions:",
        "- click: Click at coordinates (x, y)",
        "- type: Type text into the focused element",
        "- scroll: Scroll the page (up, down, left, right)",
        "- navigate: Navigate to a URL",
        "- finish: Complete the task",
        "- abort: Cancel the task",
        "",
        f"You have at most {max_steps} steps to complete the task.",
        "",
        "Respond with your action in the format:",
        '<action type="TYPE" ... />',
        "",
    ]

    if task_type == "design2code" or (task_id and task_id.startswith("design2code_")):
        content_parts.extend([
            "For Design2Code tasks:",
            "- Submit your final HTML with a submit action.",
            'Format: <action>{"type":"submit","content":"<html>...</html>"}</action>',
            "Do not wrap HTML in markdown fences inside the action content.",
            "",
        ])

    if task_description:
        content_parts.insert(2, f"Task description: {task_description}")
        content_parts.insert(3, "")

    return {
        "role": "system",
        "content": "\n".join(content_parts),
    }
