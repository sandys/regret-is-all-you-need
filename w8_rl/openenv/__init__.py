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

__all__ = [
    "W8RLAction",
    "W8RLObservation",
    "W8RLStepResult",
    "W8RLState",
    "W8RLEnvClient",
]
