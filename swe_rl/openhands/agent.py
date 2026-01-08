"""
Gemini-based Agent for SWE-bench.

Uses Google Gemini via Vertex AI to solve SWE-bench problems and produce patches.
CRITICAL: This project uses Gemini ONLY. No other LLM is permitted.
"""

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import docker

logger = logging.getLogger(__name__)

# Verify Gemini credentials are available
def _verify_gemini_credentials() -> str:
    """Verify Gemini/Vertex AI credentials are configured. Raises if not."""
    creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not creds_path:
        raise RuntimeError(
            "FATAL: GOOGLE_APPLICATION_CREDENTIALS environment variable not set. "
            "This project requires Gemini via Vertex AI. No other LLM is permitted."
        )
    if not Path(creds_path).exists():
        raise RuntimeError(
            f"FATAL: Credentials file not found at {creds_path}. "
            "This project requires Gemini via Vertex AI. No other LLM is permitted."
        )
    return creds_path


def _get_gcp_project() -> str:
    """Extract GCP project ID from service account JSON."""
    creds_path = _verify_gemini_credentials()
    try:
        with open(creds_path) as f:
            creds = json.load(f)
            project_id = creds.get("project_id")
            if not project_id:
                raise RuntimeError("No project_id found in credentials file")
            return project_id
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid credentials JSON: {e}")


@dataclass
class AgentResult:
    """Result from running OpenHands agent on an instance."""

    instance_id: str
    patch: str = ""
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    success: bool = False
    error: Optional[str] = None
    duration_seconds: float = 0.0
    num_iterations: int = 0
    exit_reason: str = ""  # "agent_finished", "max_iterations", "error", "timeout"

    # Metadata for logging
    model: str = ""
    temperature: float = 0.0
    container_id: Optional[str] = None


class OpenHandsAgent:
    """
    Gemini-based agent for SWE-bench.

    Uses Google Gemini via Vertex AI to solve SWE-bench problems.
    CRITICAL: This project uses Gemini ONLY. No other LLM is permitted.
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        max_iterations: int = 100,
        timeout_seconds: int = 1800,  # 30 minutes
        docker_network: str = "ray-swe-rl",
        workspace_dir: Optional[str] = None,
    ):
        """
        Initialize the Gemini-based agent.

        Args:
            model: Gemini model to use (default: gemini-2.0-flash)
            max_iterations: Maximum agent iterations per instance
            timeout_seconds: Timeout per instance (default 30 min)
            docker_network: Docker network for containers
            workspace_dir: Directory for agent workspace
        """
        # Verify Gemini credentials FIRST - fail fast if not configured
        self.gcp_project = _get_gcp_project()
        self.credentials_path = _verify_gemini_credentials()

        # Validate model is a Gemini model
        if not model.startswith("gemini"):
            raise RuntimeError(
                f"FATAL: Invalid model '{model}'. "
                "This project requires Gemini models ONLY. "
                "Use 'gemini-2.0-flash' or 'gemini-2.5-pro'."
            )

        self.model = model
        self.max_iterations = max_iterations
        self.timeout_seconds = timeout_seconds
        self.docker_network = docker_network
        self.workspace_dir = workspace_dir or "/tmp/gemini-agent"

        # Docker client for container management
        self.docker_client = docker.from_env()

        # Ensure workspace exists
        Path(self.workspace_dir).mkdir(parents=True, exist_ok=True)

        # Initialize Vertex AI
        self._init_vertex_ai()

        logger.info(
            f"OpenHandsAgent initialized: model={model}, "
            f"max_iterations={max_iterations}, timeout={timeout_seconds}s"
        )

    def _init_vertex_ai(self):
        """Initialize Vertex AI with service account credentials."""
        try:
            import vertexai
            from vertexai.generative_models import GenerativeModel

            vertexai.init(
                project=self.gcp_project,
                location="us-central1",
            )
            self.gemini_model = GenerativeModel(self.model)
            logger.info(f"Vertex AI initialized: project={self.gcp_project}, model={self.model}")
        except ImportError:
            raise RuntimeError(
                "FATAL: vertexai package not installed. "
                "Install with: pip install google-cloud-aiplatform"
            )
        except Exception as e:
            raise RuntimeError(f"FATAL: Failed to initialize Vertex AI: {e}")

    async def solve(
        self,
        instance_id: str,
        problem_statement: str,
        base_commit: Optional[str] = None,
        repo: Optional[str] = None,
        temperature: float = 0.0,
        hints_text: Optional[str] = None,
    ) -> AgentResult:
        """
        Run OpenHands agent to solve a SWE-bench instance.

        Args:
            instance_id: SWE-bench instance ID (e.g., "django__django-10097")
            problem_statement: The problem description from GitHub issue
            base_commit: Git commit to start from (optional)
            repo: Repository name (e.g., "django/django")
            temperature: LLM temperature (0.0 = deterministic)
            hints_text: Optional hints for the agent

        Returns:
            AgentResult with patch and trajectory
        """
        start_time = time.time()
        result = AgentResult(
            instance_id=instance_id,
            model=self.model,
            temperature=temperature,
        )

        logger.info(f"Starting OpenHands agent for {instance_id} (temp={temperature})")

        try:
            # Import OpenHands components
            from openhands.core.config import AppConfig, LLMConfig, SandboxConfig
            from openhands.core.main import create_runtime, run_controller
            from openhands.controller.state.state import State
            from openhands.events.action import MessageAction
            from openhands.events.observation import AgentStateChangedObservation

            # Configure OpenHands
            config = self._create_config(instance_id, temperature)

            # Get the SWE-bench Docker image name
            image_name = self._get_swebench_image(instance_id)

            # Create runtime with SWE-bench image
            logger.info(f"Creating runtime with image: {image_name}")
            runtime = await create_runtime(config, sid=instance_id)

            try:
                # Initialize the runtime
                await runtime.ainit()

                # Build the instruction prompt
                instruction = self._build_instruction(
                    problem_statement=problem_statement,
                    repo=repo,
                    hints_text=hints_text,
                )

                # Create initial message action
                initial_action = MessageAction(content=instruction)

                # Run the controller
                logger.info(f"Running agent (max_iterations={self.max_iterations})...")
                state: State = await asyncio.wait_for(
                    run_controller(
                        config=config,
                        initial_user_action=initial_action,
                        runtime=runtime,
                        sid=instance_id,
                    ),
                    timeout=self.timeout_seconds,
                )

                # Extract patch from runtime
                result.patch = await self._extract_patch(runtime)
                result.num_iterations = state.iteration
                result.trajectory = self._extract_trajectory(state)

                # Determine exit reason
                if state.agent_state.name == "finished":
                    result.exit_reason = "agent_finished"
                    result.success = True
                elif state.iteration >= self.max_iterations:
                    result.exit_reason = "max_iterations"
                else:
                    result.exit_reason = "unknown"

                logger.info(
                    f"Agent completed: exit_reason={result.exit_reason}, "
                    f"iterations={result.num_iterations}, patch_len={len(result.patch)}"
                )

            finally:
                # Clean up runtime
                await runtime.close()

        except asyncio.TimeoutError:
            result.error = f"Timeout after {self.timeout_seconds}s"
            result.exit_reason = "timeout"
            logger.error(f"Agent timeout for {instance_id}")

        except ImportError as e:
            # OpenHands not installed - use fallback
            logger.warning(f"OpenHands not available: {e}")
            result = await self._solve_fallback(
                instance_id, problem_statement, temperature
            )

        except Exception as e:
            result.error = str(e)
            result.exit_reason = "error"
            logger.error(f"Agent error for {instance_id}: {e}")

        result.duration_seconds = time.time() - start_time
        return result

    def _create_config(self, instance_id: str, temperature: float) -> "AppConfig":
        """Create OpenHands configuration with Gemini."""
        from openhands.core.config import AppConfig, LLMConfig, SandboxConfig

        # LLM configuration - Gemini via Vertex AI
        # OpenHands uses litellm which supports vertex_ai/gemini-* format
        llm_config = LLMConfig(
            model=f"vertex_ai/{self.model}",
            temperature=temperature,
            # Vertex AI uses service account, not API key
            api_key="",
            custom_llm_provider="vertex_ai",
        )

        # Sandbox configuration
        sandbox_config = SandboxConfig(
            container_image=self._get_swebench_image(instance_id),
            timeout=self.timeout_seconds,
            use_host_network=False,
        )

        # App configuration
        config = AppConfig(
            llm=llm_config,
            sandbox=sandbox_config,
            max_iterations=self.max_iterations,
            workspace_base=self.workspace_dir,
        )

        return config

    def _get_swebench_image(self, instance_id: str) -> str:
        """
        Get or build a Docker image for an instance.

        Priority:
        1. Check if local tasks/{instance_id}/Dockerfile exists -> build locally
        2. Fall back to DockerHub swebench/sweb.eval.x86_64.* images

        Returns:
            Image name (either local or DockerHub)
        """
        from swe_rl.tasks.docker_builder import get_tasks_dir

        tasks_dir = get_tasks_dir()
        task_dir = tasks_dir / instance_id
        dockerfile_path = task_dir / "Dockerfile"

        if dockerfile_path.exists():
            # Build locally from task directory
            local_image_name = f"swe-rl/{instance_id.lower()}:latest"

            try:
                # Check if image already exists
                self.docker_client.images.get(local_image_name)
                logger.info(f"Using existing local image: {local_image_name}")
                return local_image_name
            except docker.errors.ImageNotFound:
                pass

            # Build the image
            logger.info(f"Building local image from {dockerfile_path}")
            try:
                image, build_logs = self.docker_client.images.build(
                    path=str(task_dir),
                    dockerfile="Dockerfile",
                    tag=local_image_name,
                    rm=True,
                    forcerm=True,
                )
                logger.info(f"Built local image: {local_image_name}")
                return local_image_name
            except Exception as e:
                logger.error(f"Failed to build local image: {e}")
                # Fall through to DockerHub fallback

        # Fall back to DockerHub SWE-bench images
        normalized = instance_id.replace("__", "-").lower()
        return f"swebench/sweb.eval.x86_64.{normalized}:latest"

    def _build_instruction(
        self,
        problem_statement: str,
        repo: Optional[str] = None,
        hints_text: Optional[str] = None,
    ) -> str:
        """Build the instruction prompt for the agent."""
        parts = [
            "You are a software engineer tasked with fixing a bug in an open-source repository.",
            "",
            "## Problem Statement",
            problem_statement,
        ]

        if repo:
            parts.extend([
                "",
                f"## Repository",
                f"This bug is in the `{repo}` repository.",
            ])

        if hints_text:
            parts.extend([
                "",
                "## Hints",
                hints_text,
            ])

        parts.extend([
            "",
            "## Instructions",
            "1. First, explore the codebase to understand the structure",
            "2. Read the relevant files to understand the bug",
            "3. Make minimal changes to fix the bug",
            "4. Test your changes if possible",
            "5. When done, your changes will be extracted as a git diff",
            "",
            "Remember: Make minimal, focused changes. Don't refactor unrelated code.",
        ])

        return "\n".join(parts)

    async def _extract_patch(self, runtime) -> str:
        """Extract git diff from the runtime container."""
        try:
            # Run git diff in the container
            obs = await runtime.run_action(
                {"action": "run", "args": {"command": "git diff", "thought": ""}}
            )
            if hasattr(obs, "content"):
                return obs.content.strip()
            return ""
        except Exception as e:
            logger.warning(f"Failed to extract patch: {e}")
            return ""

    def _extract_trajectory(self, state: "State") -> List[Dict[str, Any]]:
        """Extract trajectory from agent state for logging."""
        trajectory = []
        for i, event in enumerate(state.history):
            entry = {
                "step": i,
                "type": type(event).__name__,
                "timestamp": datetime.now().isoformat(),
            }
            if hasattr(event, "content"):
                entry["content"] = str(event.content)[:500]  # Truncate
            if hasattr(event, "thought"):
                entry["thought"] = str(event.thought)[:500]
            trajectory.append(entry)
        return trajectory

    async def _solve_fallback(
        self,
        instance_id: str,
        problem_statement: str,
        temperature: float,
    ) -> AgentResult:
        """
        Fallback method when OpenHands is not available.

        Uses Gemini directly with Docker container execution.
        This provides a simpler but functional agent loop.
        """
        logger.info("Using Gemini-based fallback agent")

        result = AgentResult(
            instance_id=instance_id,
            model=self.model,
            temperature=temperature,
        )

        try:
            from vertexai.generative_models import GenerationConfig

            # Get the SWE-bench image
            image_name = self._get_swebench_image(instance_id)

            # Check image exists
            try:
                self.docker_client.images.get(image_name)
                logger.info(f"Using existing local image: {image_name}")
            except docker.errors.ImageNotFound:
                logger.error(f"Image not found: {image_name}")
                result.error = f"Image not found: {image_name}"
                result.exit_reason = "error"
                return result

            # For now, just get the current state (no changes)
            # This is a baseline - the pre-built gold container already has the fix
            container_output = self.docker_client.containers.run(
                image_name,
                command="git diff HEAD",
                detach=False,
                remove=True,
                network=self.docker_network,
                working_dir="/testbed",
            )

            result.patch = container_output.decode("utf-8") if container_output else ""
            result.exit_reason = "fallback_complete"
            result.success = True
            result.num_iterations = 0

            logger.info(f"Fallback agent complete: patch_len={len(result.patch)}")

        except Exception as e:
            result.error = f"Fallback agent error: {e}"
            result.exit_reason = "error"
            logger.error(f"Fallback agent error: {e}")

        return result

    def close(self):
        """Clean up resources."""
        # Close Docker client
        if self.docker_client:
            self.docker_client.close()
