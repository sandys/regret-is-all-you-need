"""
Early stop policies for episode termination.

Defines conditions under which an episode should terminate early,
before reaching max_steps. Policies can check for:
- Task failure signals
- Lack of progress (DOM unchanged)
- Other termination conditions
"""
from typing import Any, Dict, Protocol


class EarlyStopPolicy(Protocol):
    """Protocol for early stop decisions.

    Implementations determine if an episode should terminate early
    based on signals from the environment.
    """

    def should_stop(self, signals: Dict[str, Any], step_id: int, max_steps: int) -> bool:
        """Check if episode should terminate early.

        Args:
            signals: Environment signals (e.g., task_failed, dom_hash)
            step_id: Current step number
            max_steps: Maximum allowed steps

        Returns:
            True if episode should terminate, False to continue
        """
        ...

    def reset(self) -> None:
        """Reset state for new episode.

        Called at the start of each episode to clear any accumulated state.
        """
        ...


class DefaultStopPolicy:
    """Default: stop on task_failed or max_steps_exceeded signals.

    Simple policy that terminates when the environment signals failure
    or when the step count exceeds max_steps.
    """

    def should_stop(self, signals: Dict[str, Any], step_id: int, max_steps: int) -> bool:
        """Check default termination conditions.

        Args:
            signals: Environment signals
            step_id: Current step number
            max_steps: Maximum allowed steps

        Returns:
            True if task_failed, max_steps_exceeded signal, or step_id >= max_steps
        """
        if signals.get("task_failed"):
            return True
        if signals.get("max_steps_exceeded"):
            return True
        if step_id >= max_steps:
            return True
        return False

    def reset(self) -> None:
        """No state to reset."""
        pass


class DomProgressStopPolicy:
    """Stop if DOM unchanged for N consecutive steps.

    Detects when the agent is stuck (e.g., clicking on non-interactive elements).
    Terminates early to avoid wasting steps on unproductive actions.
    """

    def __init__(self, patience: int = 3) -> None:
        """Initialize DOM progress policy.

        Args:
            patience: Number of consecutive stale steps before termination (default: 3)
        """
        self.patience = patience
        self._stale_steps = 0
        self._last_dom_hash: str = ""

    def should_stop(self, signals: Dict[str, Any], step_id: int, max_steps: int) -> bool:
        """Check termination including DOM progress.

        Args:
            signals: Environment signals (must include dom_hash for progress check)
            step_id: Current step number
            max_steps: Maximum allowed steps

        Returns:
            True if default conditions met OR DOM stale for patience steps
        """
        # Check default conditions first
        if signals.get("task_failed"):
            return True
        if signals.get("max_steps_exceeded"):
            return True
        if step_id >= max_steps:
            return True

        # Check DOM progress
        dom_hash = signals.get("dom_hash", "")
        if dom_hash:
            if dom_hash == self._last_dom_hash:
                self._stale_steps += 1
            else:
                self._stale_steps = 0
                self._last_dom_hash = dom_hash

            if self._stale_steps >= self.patience:
                return True

        return False

    def reset(self) -> None:
        """Reset state for new episode."""
        self._stale_steps = 0
        self._last_dom_hash = ""
