"""
Console error detection for reward computation.

Uses Chrome DevTools Protocol to track JavaScript errors and warnings,
providing error-free execution signals for visual bug fixing.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ConsoleMessage:
    """Represents a console message captured from CDP."""
    level: str  # "error", "warning", "info", "log", "debug"
    text: str
    url: Optional[str] = None
    line: Optional[int] = None
    column: Optional[int] = None
    timestamp: float = 0.0


@dataclass
class ExceptionInfo:
    """Represents a JavaScript exception captured from CDP."""
    text: str
    line: Optional[int] = None
    column: Optional[int] = None
    url: Optional[str] = None
    stack_trace: Optional[str] = None


@dataclass
class ConsoleTracker:
    """
    Tracks console messages and exceptions during page interaction.
    """
    messages: List[ConsoleMessage] = field(default_factory=list)
    exceptions: List[ExceptionInfo] = field(default_factory=list)
    _listening: bool = False

    @property
    def error_count(self) -> int:
        """Count of error-level messages."""
        return sum(1 for m in self.messages if m.level == "error")

    @property
    def warning_count(self) -> int:
        """Count of warning-level messages."""
        return sum(1 for m in self.messages if m.level == "warning")

    @property
    def exception_count(self) -> int:
        """Count of uncaught exceptions."""
        return len(self.exceptions)

    def clear(self):
        """Clear all tracked messages and exceptions."""
        self.messages.clear()
        self.exceptions.clear()

    def add_message(self, level: str, text: str, **kwargs):
        """Add a console message."""
        self.messages.append(ConsoleMessage(level=level, text=text, **kwargs))

    def add_exception(self, text: str, **kwargs):
        """Add an exception."""
        self.exceptions.append(ExceptionInfo(text=text, **kwargs))


def compute_console_reward(tracker: ConsoleTracker) -> float:
    """
    Compute console error reward (1.0 = no errors, 0.0 = many errors).

    Penalties:
        - Each error: -0.15
        - Each warning: -0.05
        - Each exception: -0.25

    Args:
        tracker: ConsoleTracker with captured messages

    Returns:
        Reward from 0.0 to 1.0
    """
    error_penalty = tracker.error_count * 0.15
    warning_penalty = tracker.warning_count * 0.05
    exception_penalty = tracker.exception_count * 0.25

    total_penalty = error_penalty + warning_penalty + exception_penalty
    reward = max(0.0, 1.0 - total_penalty)

    return reward


def get_console_issues(tracker: ConsoleTracker) -> List[str]:
    """
    Get human-readable list of console issues.

    Args:
        tracker: ConsoleTracker with captured messages

    Returns:
        List of issue descriptions
    """
    issues = []

    # Add exceptions first (most severe)
    for exc in tracker.exceptions[:5]:  # Limit to first 5
        text = exc.text[:100] if exc.text else "Unknown exception"
        if exc.url and exc.line:
            issues.append(f"Uncaught exception: {text} at {exc.url}:{exc.line}")
        else:
            issues.append(f"Uncaught exception: {text}")

    # Add errors
    for msg in tracker.messages:
        if msg.level == "error":
            text = msg.text[:100] if msg.text else "Error"
            if msg.url and msg.line:
                issues.append(f"Console error: {text} at {msg.url}:{msg.line}")
            else:
                issues.append(f"Console error: {text}")
            if len(issues) >= 10:
                break

    # Add warnings (if room)
    if len(issues) < 10:
        for msg in tracker.messages:
            if msg.level == "warning":
                text = msg.text[:100] if msg.text else "Warning"
                issues.append(f"Console warning: {text}")
                if len(issues) >= 10:
                    break

    return issues


async def setup_console_tracking(cdp_client, tracker: ConsoleTracker):
    """
    Set up console message and exception tracking via CDP.

    This registers event handlers for console messages and exceptions.
    The tracker will be populated as events come in.

    Args:
        cdp_client: CDPClient instance
        tracker: ConsoleTracker to populate

    Note:
        Call this after connecting but before navigation.
        The CDP client's _receive_messages loop needs to dispatch
        these events to the registered handlers.
    """
    # Enable Runtime domain (should already be enabled)
    try:
        await cdp_client.send("Runtime.enable")
    except Exception:
        pass  # Already enabled

    # Enable Console domain
    try:
        await cdp_client.send("Console.enable")
    except Exception:
        pass

    tracker.clear()
    tracker._listening = True


def handle_console_api_called(tracker: ConsoleTracker, params: Dict[str, Any]):
    """
    Handle Runtime.consoleAPICalled event.

    Args:
        tracker: ConsoleTracker to update
        params: CDP event parameters
    """
    if not tracker._listening:
        return

    level = params.get("type", "log")
    # Map CDP types to standard levels
    level_map = {
        "error": "error",
        "warning": "warning",
        "assert": "error",
        "debug": "debug",
        "info": "info",
        "log": "log",
    }
    level = level_map.get(level, "log")

    # Extract text from args
    args = params.get("args", [])
    text_parts = []
    for arg in args:
        if arg.get("type") == "string":
            text_parts.append(arg.get("value", ""))
        elif "description" in arg:
            text_parts.append(arg.get("description", ""))

    text = " ".join(text_parts) if text_parts else ""

    # Get stack trace location
    stack_trace = params.get("stackTrace", {})
    call_frames = stack_trace.get("callFrames", [])
    url = None
    line = None
    column = None
    if call_frames:
        frame = call_frames[0]
        url = frame.get("url")
        line = frame.get("lineNumber")
        column = frame.get("columnNumber")

    tracker.add_message(
        level=level,
        text=text,
        url=url,
        line=line,
        column=column,
        timestamp=params.get("timestamp", 0),
    )


def handle_exception_thrown(tracker: ConsoleTracker, params: Dict[str, Any]):
    """
    Handle Runtime.exceptionThrown event.

    Args:
        tracker: ConsoleTracker to update
        params: CDP event parameters
    """
    if not tracker._listening:
        return

    exception_details = params.get("exceptionDetails", {})

    text = exception_details.get("text", "Unknown exception")

    # Try to get more details from the exception object
    exception_obj = exception_details.get("exception", {})
    if exception_obj.get("description"):
        text = exception_obj.get("description", text)

    url = exception_details.get("url")
    line = exception_details.get("lineNumber")
    column = exception_details.get("columnNumber")

    # Get stack trace
    stack_trace = None
    if "stackTrace" in exception_details:
        frames = exception_details["stackTrace"].get("callFrames", [])
        stack_lines = []
        for frame in frames[:5]:  # Limit stack depth
            stack_lines.append(
                f"    at {frame.get('functionName', 'anonymous')} "
                f"({frame.get('url', 'unknown')}:{frame.get('lineNumber', '?')})"
            )
        stack_trace = "\n".join(stack_lines)

    tracker.add_exception(
        text=text,
        url=url,
        line=line,
        column=column,
        stack_trace=stack_trace,
    )


async def capture_console_during_action(
    cdp_client,
    action_coro,
    wait_after: float = 1.0,
) -> ConsoleTracker:
    """
    Capture console messages/exceptions during an action.

    Args:
        cdp_client: CDPClient instance
        action_coro: Coroutine to execute (e.g., navigation)
        wait_after: Seconds to wait after action for late messages

    Returns:
        ConsoleTracker with captured messages
    """
    tracker = ConsoleTracker()
    await setup_console_tracking(cdp_client, tracker)

    # Execute the action
    await action_coro

    # Wait for any late console messages
    await asyncio.sleep(wait_after)

    tracker._listening = False
    return tracker
