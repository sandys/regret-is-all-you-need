"""
Lint tests for Ray scale-out requirements.

Per CODEX-RAY-SERVE.md:
- OpenEnv uses @serve.deployment + @serve.ingress
- ray.init must specify address and honor RAY_ADDRESS when set
- SkyRL uses Ray actor handles
"""

import ast
import pytest
from pathlib import Path


def get_serve_app_path() -> Path:
    """Get path to serve_app.py."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"


def get_ray_backed_env_path() -> Path:
    """Get path to ray_backed_env.py."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "ray_backed_env.py"


def get_session_manager_path() -> Path:
    """Get path to session_manager.py."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "session_manager.py"


class TestOpenEnvRayServe:
    """Tests for OpenEnv Ray Serve deployment."""

    def test_serve_app_exists(self):
        """serve_app.py must exist."""
        path = get_serve_app_path()
        assert path.exists(), f"serve_app.py not found at {path}"

    def test_uses_serve_deployment_decorator(self):
        """Must use @serve.deployment decorator."""
        source = get_serve_app_path().read_text()

        assert "@serve.deployment" in source, (
            "OpenEnv must use @serve.deployment decorator"
        )

    def test_uses_serve_ingress_decorator(self):
        """Must use @serve.ingress decorator for FastAPI."""
        source = get_serve_app_path().read_text()

        assert "@serve.ingress" in source, (
            "OpenEnv must use @serve.ingress decorator for FastAPI"
        )

    def test_imports_ray_serve(self):
        """Must import ray.serve."""
        source = get_serve_app_path().read_text()

        assert "from ray import serve" in source or "import ray.serve" in source, (
            "OpenEnv must import ray.serve"
        )

    def test_uses_ray_init_address(self):
        """Must use ray.init with address, honoring RAY_ADDRESS."""
        source = get_serve_app_path().read_text()

        assert "RAY_ADDRESS" in source, (
            "OpenEnv must honor RAY_ADDRESS when initializing Ray"
        )
        assert 'address="auto"' in source or "address='auto'" in source, (
            "OpenEnv must include address='auto' fallback for local development"
        )

    def test_no_ray_init_without_address(self):
        """Must NOT use ray.init() without address (would create local cluster)."""
        source = get_serve_app_path().read_text()

        # Parse AST to find ray.init calls
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check for ray.init() call
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "init":
                    if isinstance(func.value, ast.Name) and func.value.id == "ray":
                        # Check that address is specified
                        has_address = any(
                            kw.arg == "address" for kw in node.keywords
                        )
                        assert has_address, (
                            "ray.init() must specify address='auto' "
                            "(no local fallback allowed)"
                        )

    def test_has_deployment_binding(self):
        """Must expose deployment binding for serve run."""
        source = get_serve_app_path().read_text()

        assert "deployment = " in source or ".bind()" in source, (
            "OpenEnv must expose deployment binding for 'serve run'"
        )


class TestSkyRLRayUsage:
    """Tests for SkyRL Ray actor usage."""

    def test_ray_backed_env_exists(self):
        """ray_backed_env.py must exist."""
        path = get_ray_backed_env_path()
        assert path.exists(), f"ray_backed_env.py not found at {path}"

    def test_imports_ray(self):
        """Must import ray."""
        source = get_ray_backed_env_path().read_text()

        assert "import ray" in source, "SkyRL env must import ray"

    def test_uses_ray_actor_handle(self):
        """Must use Ray actor handles for EnvActor."""
        source = get_ray_backed_env_path().read_text()

        # Should reference ray.actor.ActorHandle or .remote()
        assert "ActorHandle" in source or ".remote(" in source, (
            "SkyRL env must use Ray actor handles"
        )

    def test_uses_ray_init_address(self):
        """Must use ray.init with address, honoring RAY_ADDRESS."""
        source = get_ray_backed_env_path().read_text()

        assert "RAY_ADDRESS" in source, (
            "SkyRL must honor RAY_ADDRESS when initializing Ray"
        )
        assert 'address="auto"' in source or "address='auto'" in source, (
            "SkyRL must include address='auto' fallback for local development"
        )


class TestSessionManagerRay:
    """Tests for SessionManager Ray usage."""

    def test_session_manager_exists(self):
        """session_manager.py must exist."""
        path = get_session_manager_path()
        assert path.exists(), f"session_manager.py not found at {path}"

    def test_has_ray_remote_decorator(self):
        """SessionManager must have @ray.remote decorator."""
        source = get_session_manager_path().read_text()

        assert "@ray.remote" in source, (
            "SessionManager must use @ray.remote decorator"
        )

    def test_imports_ray(self):
        """Must import ray."""
        source = get_session_manager_path().read_text()

        assert "import ray" in source, "SessionManager must import ray"


class TestNoLocalFallback:
    """Tests ensuring no local Ray fallback."""

    def test_serve_app_no_local_mode(self):
        """serve_app.py must not have local_mode fallback."""
        source = get_serve_app_path().read_text()

        # local_mode is deprecated but check anyway
        assert "local_mode" not in source, (
            "OpenEnv must not use local_mode fallback"
        )

    def test_ray_backed_env_no_local_mode(self):
        """ray_backed_env.py must not have local_mode fallback."""
        source = get_ray_backed_env_path().read_text()

        assert "local_mode" not in source, (
            "SkyRL must not use local_mode fallback"
        )
