"""
W8-RL OpenEnv Client.

Provides W8RLEnvClient for connecting to W8-RL environment servers.

Per OpenEnv spec, the client:
- MUST subclass EnvClient base class
- Connects via base_url (HTTP/WebSocket)
- Can spawn container via from_docker_image()
- Uses reset(), step(), state(), close() methods
- step() uses HTTP (sync), step_ws() uses WebSocket (async streaming)
"""

import json
import logging
from typing import Any, Dict, Optional

import httpx

from w8_rl.config import OPENENV_BASE_URL
from w8_rl.openenv.models import (
    W8RLAction,
    W8RLObservation,
    W8RLStepResult,
    W8RLState,
)

logger = logging.getLogger(__name__)

# Import OpenEnv base client for subclassing
# openenv-core provides HTTPEnvClient as the client base class
try:
    from openenv_core import HTTPEnvClient as EnvClient
    _OPENENV_CLIENT_AVAILABLE = True
except ImportError:
    # Fallback to plain class if openenv-core not installed
    EnvClient = object
    _OPENENV_CLIENT_AVAILABLE = False

# Optional websockets for step() over WebSocket
try:
    import websockets
    _WEBSOCKETS_AVAILABLE = True
except ImportError:
    _WEBSOCKETS_AVAILABLE = False


class W8RLEnvClient(EnvClient):
    """
    OpenEnv client for W8-RL environment server.

    Connects to a running W8-RL environment server via HTTP/WebSocket.

    Usage:
        # Connect to existing server
        client = W8RLEnvClient(base_url=OPENENV_BASE_URL)

        # Or spawn from Docker image
        client = W8RLEnvClient.from_docker_image("w8-rl-openenv:latest")

        # Run episode
        obs = client.reset(instance_id="django__django-12345")
        while True:
            action = W8RLAction(type="read", path="README.md")
            result = client.step(action)
            if result.done:
                break
        client.close()
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 300.0,
    ):
        """
        Initialize client with server URL.

        Args:
            base_url: URL of the environment server
            timeout: Request timeout in seconds
        """
        # Call parent __init__ if openenv_core.HTTPEnvClient is available
        # HTTPEnvClient may maintain connection state that we need to initialize
        # When openenv_core is not installed, EnvClient is 'object' which has
        # a no-arg __init__, so we skip the super() call in that case
        if _OPENENV_CLIENT_AVAILABLE:
            super().__init__(base_url)
        if base_url is None:
            base_url = OPENENV_BASE_URL
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._http_client: Optional[httpx.Client] = None
        self._instance_id: Optional[str] = None

    def _get_http_client(self) -> httpx.Client:
        """Get or create HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._http_client

    # ---------------------------------------------------------------------
    # openenv-core HTTPEnvClient abstract methods
    # ---------------------------------------------------------------------
    def _step_payload(self, action: W8RLAction) -> dict:
        """Convert action to payload (required by openenv-core)."""
        return action.model_dump()

    def _parse_result(self, payload: dict) -> W8RLStepResult:
        """Parse StepResult payload (required by openenv-core)."""
        obs_data = payload.get("observation", payload)
        observation = W8RLObservation(**obs_data)
        return W8RLStepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict) -> W8RLState:
        """Parse state payload (required by openenv-core)."""
        return W8RLState(**payload)

    @classmethod
    def from_docker_image(
        cls,
        image_name: str,
        port: int = 8000,
        network: Optional[str] = "griddly-ray-w8-rl",
        use_container_network: bool = False,
        **kwargs,
    ) -> "W8RLEnvClient":
        """
        Spawn environment container and connect to it.

        Per OpenEnv spec: This is a client-side helper that:
        1. Starts the container
        2. Waits for health check
        3. Returns connected client

        Args:
            image_name: Docker image name
            port: Port to expose
            network: Docker network to attach to
            use_container_network: If True, connect via container name on Docker
                network instead of localhost. Use this when the client is also
                running inside Docker on the same network.
            **kwargs: Additional client arguments

        Returns:
            Connected W8RLEnvClient instance
        """
        import docker
        import time

        docker_client = docker.from_env()

        # Extract instance_id from image name if present
        # Format: w8-rl-openenv-{instance_id} or just {instance_id}
        instance_id = None
        if "w8-rl-openenv-" in image_name:
            instance_id = image_name.split("w8-rl-openenv-")[-1]

        # Start container
        container_name = f"w8rl-openenv-{int(time.time())}"
        logger.info(f"Starting container {container_name} from {image_name}")

        # Only publish ports to host if not using container network
        ports_config = {f"{port}/tcp": None} if not use_container_network else None

        container = docker_client.containers.run(
            image_name,
            detach=True,
            name=container_name,
            network=network,
            ports=ports_config,
            remove=True,
            environment={
                "W8RL_INSTANCE_ID": instance_id or "",
            },
        )

        # Wait for container to be healthy
        max_retries = 30
        for i in range(max_retries):
            container.reload()
            if container.status == "running":
                # Determine base_url based on network mode
                if use_container_network and network:
                    # Connect via container name on Docker network
                    # This works when client is also inside Docker on same network
                    base_url = f"http://{container_name}:{port}"
                    logger.info(f"Container started, connecting via network: {base_url}")
                else:
                    # Connect via localhost with published port
                    ports = container.attrs["NetworkSettings"]["Ports"]
                    host_port = ports.get(f"{port}/tcp", [{}])[0].get("HostPort")
                    if not host_port:
                        time.sleep(1)
                        continue
                    base_url = f"http://localhost:{host_port}"
                    logger.info(f"Container started at {base_url}")

                # Create client
                client = cls(base_url=base_url, **kwargs)
                client._container = container
                client._docker_client = docker_client
                client._container_name = container_name

                # Wait for server to be ready
                for j in range(max_retries):
                    try:
                        resp = client._get_http_client().get("/health")
                        if resp.status_code == 200:
                            logger.info("Server is ready")
                            return client
                    except Exception:
                        pass
                    time.sleep(1)

                raise RuntimeError("Server did not become ready in time")

            time.sleep(1)

        raise RuntimeError(f"Container did not start in time: {container.status}")

    def reset(
        self,
        instance_id: Optional[str] = None,
        problem_statement: Optional[str] = None,
    ) -> W8RLObservation:
        """
        Reset environment for new episode.

        Per OpenEnv spec: POST /reset

        Args:
            instance_id: SWE-bench instance ID
            problem_statement: Optional override for problem statement

        Returns:
            Initial observation
        """
        payload = {}
        if instance_id:
            payload["instance_id"] = instance_id
            self._instance_id = instance_id
        if problem_statement:
            payload["problem_statement"] = problem_statement

        response = self._get_http_client().post("/reset", json=payload)
        response.raise_for_status()

        data = response.json()
        if "observation" in data:
            data = data["observation"]
        return W8RLObservation(**data)

    def step(self, action: W8RLAction) -> W8RLStepResult:
        """
        Execute action in environment (HTTP fallback).

        Per OpenEnv spec: Primary method is WebSocket at /step.
        This HTTP POST is a synchronous fallback for simple use cases.

        For async WebSocket streaming, use step_ws() instead.

        Args:
            action: Action to execute

        Returns:
            StepResult with observation, reward, done
        """
        response = self._get_http_client().post(
            "/step",
            json=action.model_dump(),
        )
        response.raise_for_status()

        data = response.json()

        # Parse nested observation
        obs_data = data.get("observation", {})
        observation = W8RLObservation(**obs_data)

        return W8RLStepResult(
            observation=observation,
            reward=data.get("reward", 0.0),
            done=data.get("done", False),
        )

    async def step_ws(self, action: W8RLAction) -> W8RLStepResult:
        """
        Execute action in environment via WebSocket.

        Per OpenEnv spec: WebSocket is the primary method for step().
        Allows streaming observations for long-running actions.

        Requires 'websockets' package to be installed.

        Args:
            action: Action to execute

        Returns:
            StepResult with observation, reward, done

        Raises:
            ImportError: If websockets package is not available
            RuntimeError: If connection fails
        """
        if not _WEBSOCKETS_AVAILABLE:
            raise ImportError(
                "websockets package required for step_ws(). "
                "Install with: pip install websockets"
            )

        # Convert HTTP URL to WebSocket URL
        ws_url = self.base_url.replace("http://", "ws://").replace("https://", "wss://")
        ws_url = f"{ws_url}/step"

        async with websockets.connect(ws_url) as ws:
            # Send action
            await ws.send(action.model_dump_json())

            # Receive result
            data = json.loads(await ws.recv())

            if "error" in data:
                raise RuntimeError(f"Server error: {data['error']}")

            # Parse nested observation
            obs_data = data.get("observation", {})
            observation = W8RLObservation(**obs_data)

            return W8RLStepResult(
                observation=observation,
                reward=data.get("reward", 0.0),
                done=data.get("done", False),
            )

    def state(self) -> W8RLState:
        """
        Get current episode state.

        Per OpenEnv spec: GET /state (method, not property)

        Returns:
            Current state metadata
        """
        response = self._get_http_client().get("/state")
        response.raise_for_status()

        data = response.json()
        return W8RLState(**data)

    def close(self) -> None:
        """
        Close client and clean up resources.

        Per OpenEnv spec: POST /close
        """
        try:
            self._get_http_client().post("/close")
        except Exception as e:
            logger.warning(f"Error sending close request: {e}")

        if self._http_client:
            self._http_client.close()
            self._http_client = None

        # Clean up container if we spawned it
        if hasattr(self, "_container") and self._container:
            try:
                self._container.stop(timeout=10)
            except Exception as e:
                logger.warning(f"Error stopping container: {e}")

    def __enter__(self) -> "W8RLEnvClient":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Context manager exit with cleanup."""
        self.close()
        return False
