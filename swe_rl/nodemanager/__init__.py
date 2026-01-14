"""
NodeManager: Async Docker capacity manager for Ray workers.

This module provides a FastAPI-based daemon that manages Docker containers
as Ray worker nodes. It uses aiodocker for non-blocking Docker operations.

Architecture:
- manager.py: Core logic (Docker ops, state, reconciliation)
- api.py: FastAPI routes (thin layer calling manager)
- cli.py: typer CLI (calls local FastAPI endpoint)
- models.py: Pydantic models
- config.py: Settings

Usage:
    # Start the daemon
    python -m swe_rl.nodemanager.api

    # CLI commands
    nodemanager workers list
    nodemanager workers ensure --image myimage:latest --count 2
    nodemanager health
"""

from swe_rl.nodemanager.models import WorkerInfo, WorkerRequest, HealthStatus
from swe_rl.nodemanager.client import NodeManagerClient, AsyncNodeManagerClient

__all__ = [
    "WorkerInfo",
    "WorkerRequest",
    "HealthStatus",
    "NodeManagerClient",
    "AsyncNodeManagerClient",
]
