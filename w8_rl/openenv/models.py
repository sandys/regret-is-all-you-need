"""
W8-RL OpenEnv Models.

Pydantic models for OpenEnv-compatible data structures.

Per OpenEnv spec:
- Models MUST subclass OpenEnv base types (Action, Observation, State, StepResult)
- Models use pydantic.BaseModel with Field() for validation
- Observation does NOT contain reward/done (separate in StepResult)
- State is returned by state() method (not property)

Note: OpenEnv base types are marker/protocol classes (not pydantic models),
so we use multiple inheritance: (BaseModel, OpenEnvType) to satisfy both
the OpenEnv interface contract and retain pydantic functionality.
BaseModel must come FIRST in MRO to properly handle __init__.
"""

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

# Import OpenEnv base types for subclassing
# These are marker classes from openenv-core package (pip install openenv-core)
try:
    from openenv_core import Action as OpenEnvAction
    from openenv_core import Observation as OpenEnvObservation
    from openenv_core import State as OpenEnvState
    from openenv_core import StepResult as OpenEnvStepResult
    _OPENENV_AVAILABLE = True
except ImportError:
    # Fallback: use object as marker if openenv-core not installed
    OpenEnvAction = object
    OpenEnvObservation = object
    OpenEnvState = object
    OpenEnvStepResult = object
    _OPENENV_AVAILABLE = False


class W8RLAction(BaseModel, OpenEnvAction):
    """
    OpenEnv Action model for W8-RL.

    Uses pydantic for validation per OpenEnv spec.

    Action types:
    - read: Read file content
    - search: Search for files/code patterns
    - edit: Edit file content
    - exec: Execute shell command
    - submit: Submit solution (for Design2Code: HTML content)
    - noop: No operation (wait)
    - click: Click at coordinates (x, y)
    - scroll: Scroll page (direction, amount)
    - navigate: Navigate to URL
    - finish: Mark task complete
    - abort: Abort task
    """

    type: str = Field(
        default="noop",
        description="Action type: read, search, edit, exec, submit, noop, click, scroll, navigate, finish, abort"
    )
    path: Optional[str] = Field(None, description="File path for read/edit/search")
    query: Optional[str] = Field(None, description="Search query pattern")
    content: Optional[str] = Field(None, description="Content for edit or submit action (HTML for Design2Code)")
    command: Optional[str] = Field(None, description="Shell command for exec action")
    # Inherited from OpenEnv Action - provides extensibility
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional action metadata")

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert action to dict for SWEBenchVisualEnv.

        Only includes non-None fields and non-empty metadata.
        """
        result = {}
        for k, v in self.model_dump().items():
            if k == "metadata" and not v:
                continue  # Skip empty metadata dict
            if v is not None:
                result[k] = v
        return result

    model_config = {"extra": "forbid"}


class W8RLObservation(BaseModel, OpenEnvObservation):
    """
    OpenEnv Observation model for W8-RL.

    Multiple inheritance: (BaseModel, OpenEnvObservation) satisfies
    OpenEnv interface while retaining pydantic functionality.

    Per OpenEnv spec: Observation does NOT contain reward/done.
    Those are separate fields in StepResult.
    """

    content: str = Field(..., description="Observation content (command output, file content, etc.)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional observation metadata")

    model_config = {"extra": "allow"}


class W8RLStepResult(BaseModel, OpenEnvStepResult):
    """
    OpenEnv StepResult model for W8-RL.

    Multiple inheritance: (BaseModel, OpenEnvStepResult) satisfies
    OpenEnv interface while retaining pydantic functionality.

    Per OpenEnv spec: observation, reward, and done are SEPARATE fields.
    """

    observation: W8RLObservation = Field(..., description="Environment observation")
    reward: float = Field(0.0, description="Scalar reward for this step")
    done: bool = Field(False, description="Whether episode has ended")

    model_config = {"extra": "allow"}


class W8RLState(BaseModel, OpenEnvState):
    """
    OpenEnv State model for W8-RL.

    Multiple inheritance: (BaseModel, OpenEnvState) satisfies
    OpenEnv interface while retaining pydantic functionality.

    Extends base State with W8-RL specific fields.
    Returned by state() method (not property).
    """

    episode_id: str = Field(..., description="Unique episode identifier")
    step_count: int = Field(0, description="Number of steps taken in episode")
    instance_id: str = Field(..., description="SWE-bench instance ID")

    # Optional W8-RL extensions
    task_url: Optional[str] = Field(None, description="URL of task container")
    repo: Optional[str] = Field(None, description="Repository name")
    language: Optional[str] = Field(None, description="Programming language")

    model_config = {"extra": "allow"}
