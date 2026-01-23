"""
W8-RL OpenEnv Ray Serve Deployment.

Provides HTTP endpoints for OpenEnv-compatible environment via Ray Serve.

Per CODEX-RAY-SERVE.md:
- Uses @serve.deployment + @serve.ingress for FastAPI
- Connects to SessionManager actor for env routing
- ray.init(address="auto") - no local fallback

Usage:
    # Start with Ray Serve
    serve run w8_rl.openenv.serve_app:deployment

    # Or via Python
    from w8_rl.openenv.serve_app import deployment
    serve.run(deployment.bind())
"""

import asyncio
import logging
import os
from typing import Any, Dict, Optional

import ray
from ray import serve
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from w8_rl.openenv.models import W8RLAction
from w8_rl.openenv.obsref_adapter import obsref_to_observation
from w8_rl.openenv.session_manager import SessionManager, SessionManagerBase
from w8_rl.rollout.config import RolloutConfig

logger = logging.getLogger(__name__)


# Request/Response models
# Per CODEX-RAY-SERVE.md spec (lines 41-48):
# - POST /reset accepts {instance_id, problem_statement} only
# - POST /step accepts only action fields (W8RLAction)
# - Session tracking is server-side only

class ResetRequest(BaseModel):
    """
    Request body for /reset endpoint.

    Per OpenEnv spec: only instance_id and problem_statement required.
    No session_id, epoch, or step_id - those are server-side tracked.
    """

    instance_id: str
    problem_statement: Optional[str] = None


class StepRequest(BaseModel):
    """
    Request body for /step endpoint.

    Per OpenEnv spec: only action fields from W8RLAction.
    Server tracks session_id, epoch, step_id internally.
    """

    type: str = "noop"
    path: Optional[str] = None
    query: Optional[str] = None
    content: Optional[str] = None
    command: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class CloseRequest(BaseModel):
    """Request body for /close endpoint."""

    # No parameters needed - server tracks single active session
    pass


# FastAPI app for ingress
app = FastAPI(
    title="W8-RL OpenEnv Ray Serve",
    description="OpenEnv-compatible environment server via Ray Serve",
    version="1.0.0",
)


@serve.deployment(
    num_replicas=1,
    ray_actor_options={"num_cpus": 0.5},
)
@serve.ingress(app)
class OpenEnvDeployment:
    """
    Ray Serve deployment for OpenEnv interface.

    Provides HTTP endpoints that route to EnvActors via SessionManager.

    Per CODEX-RAY-SERVE.md: Single-session per server instance for OpenEnv
    compatibility. Scale-out is achieved via multiple server instances.
    """

    def __init__(self, cdp_url: Optional[str] = None, adb_host: Optional[str] = None):
        """Initialize deployment with SessionManager."""
        # Connect to Ray (must be already initialized)
        # Use explicit RAY_ADDRESS when provided; fallback to auto for local dev.
        if not ray.is_initialized():
            ray_address = os.getenv("RAY_ADDRESS")
            if ray_address:
                ray.init(address=ray_address, ignore_reinit_error=True)
            else:
                ray.init(address="auto")

        # Get or create SessionManager actor
        try:
            self._session_manager = ray.get_actor("session_manager")
            logger.info("Connected to existing SessionManager")
        except ValueError:
            # Create new SessionManager
            config = RolloutConfig()
            env_cdp = cdp_url or os.getenv("W8RL_CDP_URL") or os.getenv("CDP_URL")
            if env_cdp:
                config.cdp_url = env_cdp
            env_adb = adb_host or os.getenv("W8RL_ADB_HOST") or os.getenv("ADB_HOST")
            if env_adb:
                config.adb_host = env_adb
            self._session_manager = SessionManager.options(
                name="session_manager",
                lifetime="detached",
            ).remote(config=config)
            logger.info("Created new SessionManager")

        # Single-session state (server-side tracking)
        self._state_lock = asyncio.Lock()
        self._current_session_id: Optional[str] = None
        self._current_task_id: Optional[str] = None
        self._current_epoch: int = 0
        self._current_step_id: int = 0
        self._last_url: str = ""

        # Ray call timeout for OpenEnv endpoints
        self._ray_timeout_s = float(os.getenv("W8RL_OPENENV_RAY_TIMEOUT_S", "30"))

        # Start the session manager (tracked task)
        self._startup_task = asyncio.create_task(self._start_session_manager())
        self._startup_task.add_done_callback(self._log_startup_task_error)

    def _log_startup_task_error(self, task: asyncio.Task) -> None:
        try:
            task.result()
        except Exception as e:
            logger.error(f"SessionManager startup task failed: {e}")

    async def _await_ray(self, coro, timeout_s: Optional[float] = None):
        timeout = timeout_s or self._ray_timeout_s
        return await asyncio.wait_for(coro, timeout=timeout)

    async def _start_session_manager(self):
        """Start SessionManager background tasks."""
        try:
            await self._session_manager.start.remote()
        except Exception as e:
            logger.error(f"Failed to start SessionManager: {e}")

    async def _close_current_session(self):
        """Close current session if exists."""
        if self._current_session_id:
            try:
                await self._await_ray(
                    self._session_manager.close_session.remote(
                        self._current_session_id
                    )
                )
                logger.info(f"Closed previous session {self._current_session_id}")
            except Exception as e:
                logger.warning(f"Error closing session: {e}")
            finally:
                self._current_session_id = None
                self._current_task_id = None
                self._current_epoch = 0
                self._current_step_id = 0

    @app.get("/health")
    async def health(self) -> Dict[str, str]:
        """Health check endpoint."""
        return {"status": "healthy", "backend": "ray_serve"}

    @app.post("/reset")
    async def reset(self, request: ResetRequest) -> Dict[str, Any]:
        """
        Reset environment for new episode.

        Per OpenEnv spec (CODEX-RAY-SERVE.md lines 41-48):
        - Accepts {instance_id, problem_statement} only
        - Closes any existing session (single-session semantics)
        - Session tracking is server-side only
        """
        async with self._state_lock:
            try:
                # Close any existing session (single-session per server)
                await self._close_current_session()

                # Build task payload
                task_payload = {
                    "task_id": request.instance_id,
                    "problem_statement": request.problem_statement or "",
                }

                # Load task spec for Design2Code metadata (reference image/html)
                try:
                    from w8_rl.tasks.executor import TaskExecutor
                    executor = TaskExecutor()
                    spec = executor.load_task(request.instance_id)
                    if spec.reference_image:
                        task_payload["reference_image"] = str(spec.reference_image)
                    if spec.reference_html_path:
                        task_payload["reference_html"] = str(spec.reference_html_path)
                    if spec.task_type:
                        task_payload["task_type"] = spec.task_type
                except Exception as e:
                    logger.warning(f"Failed to load TaskSpec for {request.instance_id}: {e}")

                # Create session via SessionManager (starts task container)
                session_id = await self._await_ray(
                    self._session_manager.create_session.remote(
                        task_id=request.instance_id,
                        task_payload=task_payload,
                    )
                )

                # Get actor and reset
                actor = await self._await_ray(
                    self._session_manager.get_actor.remote(session_id)
                )
                if not actor:
                    raise HTTPException(status_code=500, detail="Failed to get EnvActor")

                # Get serve_url from session
                session_info = await self._await_ray(
                    self._session_manager.get_session_info.remote(session_id)
                )
                if session_info:
                    task_payload["serve_url"] = session_info.get("serve_url")
                    task_payload["serve_port"] = session_info.get("serve_port")

                # Reset environment
                obs_ref, epoch, step_id = await self._await_ray(
                    actor.reset_external.remote(task_payload)
                )

                # Update server-side state
                self._current_session_id = session_id
                self._current_task_id = request.instance_id
                self._current_epoch = epoch
                self._current_step_id = step_id
                self._last_url = obs_ref.url

                # Update session state in manager
                await self._await_ray(
                    self._session_manager.update_session.remote(
                        session_id=session_id,
                        epoch=epoch,
                        step_id=step_id,
                    )
                )

                # Convert to OpenEnv observation
                observation = obsref_to_observation(obs_ref, include_screenshot=True)

                return {
                    "observation": observation.model_dump(),
                }

            except Exception as e:
                logger.error(f"Reset failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))

    @app.post("/step")
    async def step(self, request: StepRequest) -> Dict[str, Any]:
        """
        Execute action in environment.

        Per OpenEnv spec (CODEX-RAY-SERVE.md lines 41-48):
        - Accepts only W8RLAction fields
        - Server tracks session_id, epoch, step_id internally
        """
        async with self._state_lock:
            try:
                # Check for active session
                if not self._current_session_id:
                    raise HTTPException(
                        status_code=400,
                        detail="No active session. Call /reset first.",
                    )

                # Get actor for current session
                actor = await self._await_ray(
                    self._session_manager.get_actor.remote(self._current_session_id)
                )
                if not actor:
                    raise HTTPException(
                        status_code=500,
                        detail="Session actor not found",
                    )

                # Build action string from request
                # Convert StepRequest to action string for EnvActor
                import json
                action_dict = {
                    "type": request.type,
                }
                if request.path:
                    action_dict["path"] = request.path
                if request.query:
                    action_dict["query"] = request.query
                if request.content:
                    action_dict["content"] = request.content
                if request.command:
                    action_dict["command"] = request.command
                if request.metadata:
                    action_dict["metadata"] = request.metadata

                action_str = json.dumps(action_dict)

                # Execute step with server-tracked epoch/step_id
                obs_ref, reward, done, info = await self._await_ray(
                    actor.step_external.remote(
                        action=action_str,
                        epoch=self._current_epoch,
                        step_id=self._current_step_id,
                    )
                )

                # Update server-side state
                if not done:
                    self._current_step_id += 1
                self._last_url = obs_ref.url

                # Update session state in manager
                await self._await_ray(
                    self._session_manager.update_session.remote(
                        session_id=self._current_session_id,
                        epoch=self._current_epoch,
                        step_id=self._current_step_id,
                    )
                )

                # Convert to OpenEnv observation
                observation = obsref_to_observation(obs_ref, include_screenshot=True)

                return {
                    "observation": observation.model_dump(),
                    "reward": reward,
                    "done": done,
                }

            except ValueError as e:
                # Epoch/step mismatch
                raise HTTPException(status_code=400, detail=str(e))
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Step failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))

    @app.post("/close")
    async def close(self) -> Dict[str, str]:
        """
        Close session and clean up resources.

        Per OpenEnv spec: POST /close
        Single-session semantics: closes current session, no params needed.
        """
        async with self._state_lock:
            try:
                if not self._current_session_id:
                    return {"status": "no_session"}

                await self._close_current_session()

                return {"status": "closed"}

            except Exception as e:
                logger.error(f"Close failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))

    @app.get("/state")
    async def state(self) -> Dict[str, Any]:
        """
        Get current environment state.

        Per OpenEnv spec: GET /state returns W8RLState.
        """
        async with self._state_lock:
            if not self._current_session_id:
                raise HTTPException(status_code=404, detail="No active session")

        from w8_rl.openenv.models import W8RLState

        state = W8RLState(
            episode_id=self._current_session_id,
            step_count=self._current_step_id,
            instance_id=self._current_task_id or "",
            task_url=self._last_url,
        )

        return state.model_dump()

    @app.websocket("/step")
    async def step_websocket(self, websocket: WebSocket):
        """
        WebSocket endpoint for streaming step execution.

        Per OpenEnv spec (CODEX-RAY-SERVE.md line 46):
        WebSocket /step required for streaming (HTTP fallback allowed).

        Message format (JSON):
        - Request: {"type": "...", "content": "...", ...} (W8RLAction fields)
        - Response: {"observation": {...}, "reward": float, "done": bool}
        """
        await websocket.accept()

        try:
            while True:
                # Receive action JSON
                data = await websocket.receive_json()

                async with self._state_lock:
                    # Check for active session
                    if not self._current_session_id:
                        await websocket.send_json({
                            "error": "No active session. Call /reset first.",
                        })
                        continue

                    # Get actor
                    actor = await self._await_ray(
                        self._session_manager.get_actor.remote(
                            self._current_session_id
                        )
                    )
                    if not actor:
                        await websocket.send_json({
                            "error": "Session actor not found",
                        })
                        continue

                    # Validate payload as W8RLAction
                    try:
                        action_model = W8RLAction.model_validate(data)
                    except Exception as e:
                        await websocket.send_json({
                            "error": "Invalid action payload",
                            "details": str(e),
                        })
                        continue

                    # Build action string
                    import json
                    action_str = json.dumps(action_model.model_dump(exclude_none=True))

                    # Execute step
                    try:
                        obs_ref, reward, done, info = await self._await_ray(
                            actor.step_external.remote(
                                action=action_str,
                                epoch=self._current_epoch,
                                step_id=self._current_step_id,
                            )
                        )

                        # Update state
                        if not done:
                            self._current_step_id += 1
                        self._last_url = obs_ref.url

                        # Convert to OpenEnv observation
                        observation = obsref_to_observation(obs_ref, include_screenshot=True)

                        # Send response
                        await websocket.send_json({
                            "observation": observation.model_dump(),
                            "reward": reward,
                            "done": done,
                        })

                        # Close connection if episode ended
                        if done:
                            break

                    except Exception as e:
                        logger.error(f"WebSocket step failed: {e}")
                        await websocket.send_json({
                            "error": str(e),
                            "done": True,
                        })
                        break

        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")
        except Exception as e:
            logger.error(f"WebSocket error: {e}")

    @app.get("/stats")
    async def stats(self) -> Dict[str, Any]:
        """Get deployment statistics."""
        try:
            manager_stats = await self._session_manager.get_stats.remote()
            return {
                "status": "healthy",
                "session_manager": manager_stats,
                "current_session": self._current_session_id,
                "current_task": self._current_task_id,
                "current_step": self._current_step_id,
            }
        except Exception as e:
            logger.error(f"Stats failed: {e}")
            return {"status": "error", "error": str(e)}


# Create deployment for serve run
deployment = OpenEnvDeployment.bind()


# Allow running directly for development (non-Ray Serve mode)
if __name__ == "__main__":
    import uvicorn

    # In direct mode, use the standalone FastAPI server
    # This is for development only - production should use Ray Serve
    print("WARNING: Running in standalone mode (not Ray Serve)")
    print("For production, use: serve run w8_rl.openenv.serve_app:deployment")

    from w8_rl.openenv.server.app import app as standalone_app

    uvicorn.run(standalone_app, host="0.0.0.0", port=8000)
