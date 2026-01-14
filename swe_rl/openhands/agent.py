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

    def _cleanup_stale_container(self, container_name: str):
        """Remove any existing container with the given name to avoid 409 Conflict errors."""
        try:
            container = self.docker_client.containers.get(container_name)
            logger.info(f"Removing stale container: {container_name} (status={container.status})")
            container.remove(force=True)
            logger.info(f"Removed stale container: {container_name}")
        except docker.errors.NotFound:
            # Container doesn't exist, nothing to clean up
            pass
        except Exception as e:
            logger.warning(f"Failed to remove stale container {container_name}: {e}")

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

    def _setup_workspace(self, instance_id: str, repo: str, base_commit: str) -> tuple[Path, str]:
        """
        Pre-clone the repository to a directory for the agent to work on.

        This is a shim that sets up the workspace BEFORE OpenHands starts,
        since we can't modify the pre-built OpenHands runtime.

        Uses /home/ray/app/data which maps to ./data on the host via docker-compose.
        For sibling container mounts, we need the HOST path, not the container path.

        Returns:
            Tuple of (container_path, host_path) for the cloned repository
        """
        import subprocess
        import shutil

        # Use the data directory which is mounted from host
        # Inside container: /home/ray/app/data/workspaces/...
        # On host: ${HOST_PROJECT_DIR}/data/workspaces/...
        container_workspace = Path("/home/ray/app/data/workspaces") / instance_id
        repo_dir = container_workspace / "repo"

        # Get HOST_PROJECT_DIR for volume mount path
        host_project_dir = os.environ.get("HOST_PROJECT_DIR", "")
        if host_project_dir:
            host_repo_path = f"{host_project_dir}/data/workspaces/{instance_id}/repo"
        else:
            # Fallback: assume ./data is in current directory
            host_repo_path = f"./data/workspaces/{instance_id}/repo"
            logger.warning("HOST_PROJECT_DIR not set, using relative path for volume mount")

        # Clean up any existing workspace
        if container_workspace.exists():
            shutil.rmtree(container_workspace)
        container_workspace.mkdir(parents=True)

        # Clone the repository
        repo_url = f"https://github.com/{repo}.git"
        logger.info(f"Cloning {repo_url} to {repo_dir}")

        result = subprocess.run(
            ["git", "clone", "--depth", "100", repo_url, str(repo_dir)],
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout for clone
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to clone repo: {result.stderr}")

        # Checkout the specific commit
        logger.info(f"Checking out commit {base_commit}")
        result = subprocess.run(
            ["git", "checkout", base_commit],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            # Try fetching more history if shallow clone didn't include the commit
            subprocess.run(["git", "fetch", "--unshallow"], cwd=str(repo_dir), capture_output=True)
            result = subprocess.run(
                ["git", "checkout", base_commit],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"Failed to checkout commit: {result.stderr}")

        # Remove .git directory to prevent embedded repo issues
        # The workspace is a snapshot, not a live git repo
        git_dir = repo_dir / ".git"
        if git_dir.exists():
            shutil.rmtree(git_dir)
            logger.info(f"Removed .git directory from workspace")

        logger.info(f"Workspace ready: container={repo_dir}, host={host_repo_path}")
        return repo_dir, host_repo_path

    def _extract_patch_from_host(self, repo_dir: Path) -> str:
        """
        Extract git diff from the host directory after agent finishes.

        This runs on the HOST, not in the container, so we have full access.
        """
        import subprocess

        try:
            # Stage all changes
            subprocess.run(
                ["git", "add", "-A"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
            )

            # Get the diff of staged changes
            result = subprocess.run(
                ["git", "diff", "--cached"],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
            )

            patch = result.stdout.strip()
            logger.info(f"Extracted patch from host: {len(patch)} chars")
            return patch

        except Exception as e:
            logger.warning(f"Failed to extract patch from host: {e}")
            return ""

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

        # Clean up any stale container from previous runs
        container_name = f"openhands-runtime-{instance_id}"
        self._cleanup_stale_container(container_name)

        # Setup workspace with pre-cloned repo (shim)
        container_repo_dir = None
        host_repo_path = None
        if repo and base_commit:
            try:
                container_repo_dir, host_repo_path = self._setup_workspace(instance_id, repo, base_commit)
            except Exception as e:
                logger.error(f"Failed to setup workspace: {e}")
                result.error = f"Workspace setup failed: {e}"
                result.exit_reason = "error"
                return result

        try:
            # Import OpenHands components
            from openhands.core.config import OpenHandsConfig, LLMConfig, SandboxConfig
            from openhands.core.main import (
                create_runtime,
                run_controller,
                create_registry_and_conversation_stats,
            )
            from openhands.controller.state.state import State
            from openhands.events.action import MessageAction
            from openhands.events.observation import AgentStateChangedObservation

            # Configure OpenHands (using pre-built runtime with mounted workspace)
            # Use HOST path for volume mount (sibling container pattern)
            config = self._create_config(instance_id, temperature, host_repo_path)

            # Get the SWE-bench Docker image name (for reward collection only)
            image_name = self._get_swebench_image(instance_id)

            # Create LLM registry and conversation stats
            llm_registry, conversation_stats, config = create_registry_and_conversation_stats(
                config, sid=instance_id, user_id=None
            )

            # Create runtime with SWE-bench image (synchronous)
            logger.info(f"Creating runtime with image: {image_name}")
            runtime = create_runtime(config, llm_registry=llm_registry, sid=instance_id)

            try:
                # Connect the runtime (async) - with timeout to prevent hanging
                logger.info("Connecting to runtime...")
                await asyncio.wait_for(runtime.connect(), timeout=120)

                # Build the instruction prompt (workspace is already set up)
                instruction = self._build_instruction(
                    problem_statement=problem_statement,
                    repo=repo,
                    base_commit=base_commit,
                    hints_text=hints_text,
                    workspace_ready=container_repo_dir is not None,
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

                # Extract patch from container's perspective of the shared directory
                # (container_repo_dir points to /home/ray/app/data/workspaces/.../repo)
                if container_repo_dir:
                    result.patch = self._extract_patch_from_host(container_repo_dir)
                else:
                    result.patch = await self._extract_patch(runtime)
                result.num_iterations = state.iteration
                result.trajectory = self._extract_trajectory(state)

                # Determine exit reason
                if state.agent_state.name == "finished":
                    result.exit_reason = "agent_finished"
                    result.success = True
                elif state.iteration is not None and state.iteration >= self.max_iterations:
                    result.exit_reason = "max_iterations"
                elif state.agent_state.name == "error":
                    result.exit_reason = "error"
                else:
                    result.exit_reason = "unknown"

                logger.info(
                    f"Agent completed: exit_reason={result.exit_reason}, "
                    f"iterations={result.num_iterations}, patch_len={len(result.patch)}"
                )

            finally:
                # Clean up runtime (synchronous)
                runtime.close()

        except asyncio.TimeoutError as e:
            # Determine what timed out based on context
            if "runtime" in str(e).lower() or result.num_iterations == 0:
                result.error = "Timeout connecting to runtime (120s)"
                logger.error(f"Runtime connect timeout for {instance_id}")
            else:
                result.error = f"Agent timeout after {self.timeout_seconds}s"
                logger.error(f"Agent timeout for {instance_id}")
            result.exit_reason = "timeout"

        except ImportError as e:
            # OpenHands not installed - FAIL explicitly, don't fake success
            result.error = f"OpenHands is required but not installed: {e}"
            result.exit_reason = "error"
            result.success = False
            logger.error(f"FATAL: OpenHands not available for {instance_id}: {e}")

        except Exception as e:
            import traceback
            result.error = str(e)
            result.exit_reason = "error"
            logger.error(f"Agent error for {instance_id}: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")

        result.duration_seconds = time.time() - start_time
        return result

    def _create_config(self, instance_id: str, temperature: float, host_repo_path: Optional[str] = None) -> "OpenHandsConfig":
        """Create OpenHands configuration with Gemini."""
        from openhands.core.config import OpenHandsConfig, LLMConfig, SandboxConfig

        # LLM configuration - Gemini via Vertex AI
        # OpenHands uses litellm which supports vertex_ai/gemini-* format
        llm_config = LLMConfig(
            model=f"vertex_ai/{self.model}",
            temperature=temperature,
            # Vertex AI uses service account, not API key
            api_key=None,
            custom_llm_provider="vertex_ai",
        )

        # Sandbox configuration
        # Use pre-built OpenHands runtime to skip the build step.
        # The build fails on Debian Trixie due to missing libgl1-mesa-glx package.
        container_name = f"openhands-runtime-{instance_id}"

        # Build volume mount string if host_repo_path is provided
        # Format: "host_path:container_path" or "host_path:container_path:rw"
        # This is the HOST path that Docker will mount to the sibling container
        volumes_str = None
        if host_repo_path:
            # Mount the pre-cloned repo to /workspace in the container
            volumes_str = f"{host_repo_path}:/workspace"
            logger.info(f"Mounting workspace volume: {volumes_str}")

        sandbox_config = SandboxConfig(
            # Use pre-built runtime image - skips the build entirely
            runtime_container_image="ghcr.io/all-hands-ai/runtime:0.57-nikolaik",
            timeout=self.timeout_seconds,
            use_host_network=False,
            # Keep runtime alive after controller finishes so we can extract patch
            keep_runtime_alive=True,
            # Connect to runtime container by name on shared network
            local_runtime_url=f"http://{container_name}",
            # Mount the pre-cloned workspace if provided
            volumes=volumes_str,
            # Start container on ray-swe-rl network for DNS resolution
            docker_runtime_kwargs={"network": "ray-swe-rl"},
        )

        # OpenHands configuration (replaces old AppConfig)
        # llms is now a dict with named configs
        config = OpenHandsConfig(
            llms={"llm": llm_config},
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
            # Use same normalization as TaskSpec.image_name
            normalized = instance_id.lower().replace("__", "-").replace("/", "-")
            local_image_name = f"swe-rl/{normalized}:latest"

            try:
                # Check if image already exists
                self.docker_client.images.get(local_image_name)
                logger.info(f"Using existing local image: {local_image_name}")
                return local_image_name
            except docker.errors.ImageNotFound:
                pass

            # Build the image (requires BuildKit for --mount)
            # Use 'docker buildx build' which always uses BuildKit
            logger.info(f"Building local image from {dockerfile_path}")
            try:
                import subprocess
                result = subprocess.run(
                    ["docker", "buildx", "build", "-t", local_image_name, "-f", "Dockerfile", "--load", "."],
                    cwd=str(task_dir),
                    capture_output=True,
                    text=True,
                    timeout=600,  # 10 minute timeout for build
                )
                if result.returncode == 0:
                    logger.info(f"Built local image: {local_image_name}")
                    return local_image_name
                else:
                    logger.error(f"Failed to build local image: {result.stderr}")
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
        base_commit: Optional[str] = None,
        hints_text: Optional[str] = None,
        workspace_ready: bool = False,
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

        if workspace_ready:
            # Workspace is pre-cloned and mounted at /workspace
            parts.extend([
                "",
                "## Workspace",
                "The repository has already been cloned and is available at `/workspace`.",
                f"It is checked out at commit `{base_commit}`.",
                "You can start working on the bug immediately.",
            ])
        else:
            # Need to clone manually
            parts.extend([
                "",
                "## Setup",
                "First, clone the repository and check out the correct commit:",
            ])
            if repo and base_commit:
                parts.extend([
                    "```bash",
                    f"cd /workspace",
                    f"git clone https://github.com/{repo}.git repo",
                    f"cd repo",
                    f"git checkout {base_commit}",
                    "```",
                ])
            else:
                parts.extend([
                    "(The repository should already be available in the workspace)",
                ])

        parts.extend([
            "",
            "## Instructions",
        ])

        if workspace_ready:
            parts.extend([
                "1. The repository is already at `/workspace` - start exploring the codebase",
                "2. Read the relevant files to understand the bug",
                "3. Make minimal changes to fix the bug",
                "4. Test your changes if possible",
                "5. When done, your changes will be extracted as a git diff",
            ])
        else:
            parts.extend([
                "1. Clone the repository and checkout the specified commit (see Setup above)",
                "2. Explore the codebase to understand the structure",
                "3. Read the relevant files to understand the bug",
                "4. Make minimal changes to fix the bug",
                "5. Test your changes if possible",
                "6. When done, your changes will be extracted as a git diff",
            ])

        parts.extend([
            "",
            "Remember: Make minimal, focused changes. Don't refactor unrelated code.",
        ])

        return "\n".join(parts)

    async def _extract_patch(self, runtime) -> str:
        """Extract git diff from the runtime container."""
        try:
            from openhands.events.action import CmdRunAction

            # First stage all changes, then get diff
            # The agent clones the repo to /workspace/repo
            stage_action = CmdRunAction(command="cd /workspace/repo && git add -A 2>/dev/null || true")
            runtime.run_action(stage_action)

            # Get the diff of staged changes
            action = CmdRunAction(command="cd /workspace/repo && git diff --cached 2>/dev/null || echo ''")
            obs = runtime.run_action(action)  # Synchronous call
            if hasattr(obs, "content"):
                content = obs.content.strip()
                # Check if we got an error instead of a diff
                if content.startswith("warning:") or content.startswith("usage:") or "fatal:" in content:
                    logger.warning(f"git diff returned error: {content[:200]}")
                    return ""
                return content
            return ""
        except ConnectionRefusedError as e:
            logger.warning(f"Runtime disconnected before patch extraction: {e}")
            return ""
        except OSError as e:
            if e.errno == 111:  # Connection refused
                logger.warning(f"Runtime disconnected before patch extraction: {e}")
                return ""
            raise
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

    async def solve_design2code(
        self,
        instance_id: str,
        reference_image_path: str,
        problem_statement: str,
        temperature: float = 0.0,
    ) -> AgentResult:
        """
        Solve a Design2Code task using Gemini's vision capabilities.

        Args:
            instance_id: Design2Code instance ID
            reference_image_path: Path to the reference screenshot
            problem_statement: The problem description
            temperature: LLM temperature

        Returns:
            AgentResult with generated HTML as the patch
        """
        import base64
        from vertexai.generative_models import Part, GenerationConfig

        start_time = time.time()
        result = AgentResult(
            instance_id=instance_id,
            model=self.model,
            temperature=temperature,
        )

        logger.info(f"Starting Design2Code generation for {instance_id}")

        try:
            # Load the reference image
            image_path = Path(reference_image_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Reference image not found: {reference_image_path}")

            # Read and encode image
            with open(image_path, "rb") as f:
                image_data = f.read()
            image_base64 = base64.b64encode(image_data).decode("utf-8")

            # Determine image MIME type
            suffix = image_path.suffix.lower()
            mime_type = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".gif": "image/gif",
                ".webp": "image/webp",
            }.get(suffix, "image/png")

            # Create the image part for Gemini
            image_part = Part.from_data(data=image_data, mime_type=mime_type)

            # Build the prompt
            prompt = """You are an expert frontend developer. Your task is to recreate the webpage shown in the image as HTML and CSS code.

Requirements:
1. Create a complete, self-contained HTML file
2. Include all CSS inline within <style> tags
3. Match the layout, colors, fonts, and spacing as closely as possible
4. Use semantic HTML elements where appropriate
5. Do not use JavaScript unless absolutely necessary for layout
6. Make sure the page looks identical to the screenshot

Output ONLY the HTML code, nothing else. Start with <!DOCTYPE html> and end with </html>.
Do not include any explanations or markdown code blocks - just the raw HTML."""

            # Generate with Gemini
            generation_config = GenerationConfig(
                temperature=temperature,
                max_output_tokens=8192,
            )

            logger.info("Sending image to Gemini for HTML generation...")
            response = self.gemini_model.generate_content(
                [image_part, prompt],
                generation_config=generation_config,
            )

            # Extract the HTML from the response
            generated_html = response.text.strip()

            # Clean up if wrapped in markdown code blocks
            if generated_html.startswith("```html"):
                generated_html = generated_html[7:]
            if generated_html.startswith("```"):
                generated_html = generated_html[3:]
            if generated_html.endswith("```"):
                generated_html = generated_html[:-3]
            generated_html = generated_html.strip()

            result.patch = generated_html
            result.success = True
            result.exit_reason = "agent_finished"
            result.num_iterations = 1

            logger.info(f"Design2Code generation complete: {len(generated_html)} chars")

        except Exception as e:
            result.error = str(e)
            result.exit_reason = "error"
            result.success = False
            logger.error(f"Design2Code generation failed for {instance_id}: {e}")

        result.duration_seconds = time.time() - start_time
        return result

    def close(self):
        """Clean up resources."""
        # Close Docker client
        if self.docker_client:
            self.docker_client.close()
