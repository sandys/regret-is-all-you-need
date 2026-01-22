"""
W8-RL OpenEnv Package.

Provides OpenEnv-compatible environment interface for SWE-bench tasks.

OpenEnv is a universal environment interface (meta-pytorch spec) that uses
a client/server architecture:
- Server (W8RLEnvironment): Runs inside Docker, exposes HTTP/WebSocket
- Client (W8RLEnvClient): Used by trainer, connects to server

Exports:
    - W8RLAction: Structured action model (pydantic)
    - W8RLObservation: Observation model (no reward/done)
    - W8RLStepResult: Step result with separate reward/done
    - W8RLState: Episode state metadata
    - W8RLEnvClient: Client for connecting to environment server
"""

from w8_rl.openenv.models import (
    W8RLAction,
    W8RLObservation,
    W8RLStepResult,
    W8RLState,
)
from w8_rl.openenv.client import W8RLEnvClient
from w8_rl.openenv.obsref_adapter import (
    obsref_to_observation,
    observation_to_obsref,
)
from w8_rl.openenv.session_manager import (
    SessionManager,
    SessionManagerBase,
    SessionInfo,
)

__all__ = [
    # Models
    "W8RLAction",
    "W8RLObservation",
    "W8RLStepResult",
    "W8RLState",
    # Client
    "W8RLEnvClient",
    # ObsRef adapter
    "obsref_to_observation",
    "observation_to_obsref",
    # Session management
    "SessionManager",
    "SessionManagerBase",
    "SessionInfo",
]
