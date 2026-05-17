"""
W8-RL OpenEnv FastAPI Server.

Provides HTTP/WebSocket endpoints for OpenEnv-compatible environment.

Per OpenEnv spec:
- POST /reset: Initialize new episode
- POST/WebSocket /step: Execute action
- GET /state: Get current state
- POST /close: Clean up resources
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from w8_rl.openenv.models import W8RLAction
from w8_rl.openenv.server.design2code_environment import W8RLD2CEnvironment
from w8_rl.openenv.server.environment import W8RLEnvironment

logger = logging.getLogger(__name__)


# Request/Response models
class ResetRequest(BaseModel):
    """Request body for /reset endpoint."""
    instance_id: Optional[str] = None
    problem_statement: Optional[str] = None


class StepRequest(BaseModel):
    """Request body for /step endpoint."""
    type: str
    path: Optional[str] = None
    query: Optional[str] = None
    content: Optional[str] = None
    command: Optional[str] = None


# Global environment instance
_env: Optional[object] = None


def get_env() -> W8RLEnvironment:
    """Get or create environment instance."""
    global _env
    if _env is None:
        task_type = os.environ.get("W8RL_TASK_TYPE", "swebench").lower()
        if task_type == "design2code":
            _env = W8RLD2CEnvironment(
                cdp_url=os.environ.get("W8RL_CDP_URL", "http://localhost:9224"),
                docker_network=os.environ.get("W8RL_DOCKER_NETWORK", "griddly-ray-w8-rl"),
                max_turns=int(os.environ.get("W8RL_MAX_TURNS", "1")),
                android_container=os.environ.get("W8RL_ANDROID_CONTAINER", "griddly-android-world"),
                run_official_eval=os.environ.get("W8RL_D2C_OFFICIAL_EVAL", "0") == "1",
            )
        else:
            _env = W8RLEnvironment(
                cdp_url=os.environ.get("W8RL_CDP_URL", "http://localhost:9224"),
                docker_network=os.environ.get("W8RL_DOCKER_NETWORK", "griddly-ray-w8-rl"),
                max_turns=int(os.environ.get("W8RL_MAX_TURNS", "30")),
                dataset=os.environ.get("W8RL_DATASET", "verified"),
            )
    return _env


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    logger.info("W8-RL OpenEnv server starting...")
    yield
    logger.info("W8-RL OpenEnv server shutting down...")
    if _env is not None:
        _env.close()


# Create FastAPI app
app = FastAPI(
    title="W8-RL OpenEnv Server",
    description="OpenEnv-compatible environment server for SWE-bench tasks",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/reset")
async def reset(request: ResetRequest) -> Dict[str, Any]:
    """
    Reset environment for new episode.

    Per OpenEnv spec: POST /reset
    """
    env = get_env()

    # Get instance_id from request or environment variable
    instance_id = request.instance_id or os.environ.get("W8RL_INSTANCE_ID")
    if not instance_id:
        raise HTTPException(
            status_code=400,
            detail="instance_id is required (in request or W8RL_INSTANCE_ID env var)",
        )

    try:
        observation = env.reset(
            instance_id=instance_id,
            problem_statement=request.problem_statement,
        )
        return observation.model_dump()
    except Exception as e:
        logger.error(f"Reset failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
async def step(request: StepRequest) -> Dict[str, Any]:
    """
    Execute action in environment (HTTP fallback).

    Per OpenEnv spec: Primary method is WebSocket, HTTP is fallback.
    """
    env = get_env()

    try:
        action = W8RLAction(
            type=request.type,
            path=request.path,
            query=request.query,
            content=request.content,
            command=request.command,
        )
        result = env.step(action)
        return {
            "observation": result.observation.model_dump(),
            "reward": result.reward,
            "done": result.done,
        }
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Step failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/step")
async def step_websocket(websocket: WebSocket):
    """
    Execute action in environment (WebSocket).

    Per OpenEnv spec: Primary method for step() is WebSocket.
    Allows streaming observations for long-running actions.
    """
    await websocket.accept()
    env = get_env()

    try:
        while True:
            # Receive action
            action_data = await websocket.receive_json()

            try:
                action = W8RLAction(**action_data)
                result = env.step(action)

                # Send result
                await websocket.send_json({
                    "observation": result.observation.model_dump(),
                    "reward": result.reward,
                    "done": result.done,
                })

                # Close if episode done
                if result.done:
                    break

            except RuntimeError as e:
                await websocket.send_json({"error": str(e)})
                break
            except Exception as e:
                logger.error(f"Step failed: {e}")
                await websocket.send_json({"error": str(e)})
                break

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    finally:
        await websocket.close()


@app.get("/state")
async def state() -> Dict[str, Any]:
    """
    Get current episode state.

    Per OpenEnv spec: GET /state (method, not property)
    """
    env = get_env()
    return env.state().model_dump()


@app.post("/close")
async def close() -> Dict[str, str]:
    """
    Clean up environment resources.

    Per OpenEnv spec: POST /close
    """
    global _env
    if _env is not None:
        _env.close()
        _env = None
    return {"status": "closed"}


# Allow running directly for development
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
