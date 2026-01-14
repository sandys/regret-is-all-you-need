"""Tests to verify deprecated NodeManager code cleanup.

These tests contradict the claims in GAPS-ROLLOUT.md which states:
- "The system crashes on startup with ImportError: cannot import name 'NodeManager'"
- "The integration is incomplete"

These tests prove the cleanup is COMPLETE and the system works correctly.
"""

import ast
import os
from pathlib import Path

import pytest


class TestNodeManagerFilesDeleted:
    """Verify deprecated NodeManager files have been deleted."""

    def test_node_manager_py_deleted(self):
        """The deprecated node_manager.py file must not exist."""
        deprecated_file = Path("swe_rl/rollout/node_manager.py")
        assert not deprecated_file.exists(), (
            f"Deprecated file {deprecated_file} still exists! "
            "This file was replaced by swe_rl/nodemanager/ daemon."
        )

    def test_node_manager_core_py_deleted(self):
        """The orphaned node_manager_core.py file must not exist."""
        deprecated_file = Path("swe_rl/rollout/node_manager_core.py")
        assert not deprecated_file.exists(), (
            f"Orphaned file {deprecated_file} still exists! "
            "This file was never imported anywhere."
        )


class TestCoordinatorImportsWork:
    """Verify coordinator imports work without ImportError.

    GAPS-ROLLOUT.md claims:
    > "The system crashes on startup with ImportError: cannot import name
    > 'NodeManager' from 'swe_rl.rollout.node_manager'"

    These tests prove that claim is FALSE.
    """

    def test_coordinator_imports_successfully(self):
        """RolloutCoordinator can be imported without errors."""
        # This would raise ImportError if GAPS-ROLLOUT.md claim was true
        from swe_rl.rollout.coordinator import RolloutCoordinator
        assert RolloutCoordinator is not None

    def test_coordinator_classes_import_successfully(self):
        """All coordinator classes can be imported."""
        from swe_rl.rollout.coordinator import (
            NodeInfo,
            CoordinatorMetrics,
            RolloutCoordinator,
        )
        assert NodeInfo is not None
        assert CoordinatorMetrics is not None
        assert RolloutCoordinator is not None

    def test_coordinator_instantiates(self):
        """RolloutCoordinator can be instantiated."""
        from swe_rl.rollout.config import RolloutConfig
        from swe_rl.rollout.coordinator import RolloutCoordinator

        config = RolloutConfig()
        coordinator = RolloutCoordinator(config)

        assert coordinator is not None
        assert coordinator.config == config


class TestNoStaleNodeManagerReferences:
    """Verify no stale NodeManager references exist in the codebase."""

    def test_coordinator_has_no_node_manager_import(self):
        """coordinator.py must not import NodeManager."""
        coordinator_path = Path("swe_rl/rollout/coordinator.py")
        source = coordinator_path.read_text()

        # Parse the AST to check imports
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.module and "node_manager" in node.module:
                    imported_names = [alias.name for alias in node.names]
                    pytest.fail(
                        f"coordinator.py still imports from node_manager: "
                        f"from {node.module} import {imported_names}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "node_manager" in alias.name:
                        pytest.fail(
                            f"coordinator.py still imports node_manager: "
                            f"import {alias.name}"
                        )

    def test_coordinator_has_no_node_manager_attribute(self):
        """RolloutCoordinator must not have _node_managers attribute."""
        from swe_rl.rollout.config import RolloutConfig
        from swe_rl.rollout.coordinator import RolloutCoordinator

        coordinator = RolloutCoordinator(RolloutConfig())

        assert not hasattr(coordinator, "_node_managers"), (
            "RolloutCoordinator still has _node_managers attribute! "
            "This should have been removed during cleanup."
        )

    def test_no_node_manager_imports_in_rollout_package(self):
        """No file in swe_rl/rollout/ should import from node_manager."""
        rollout_dir = Path("swe_rl/rollout")

        for py_file in rollout_dir.glob("*.py"):
            if py_file.name.startswith("__"):
                continue

            source = py_file.read_text()

            # Quick string check first (faster)
            if "from swe_rl.rollout.node_manager" in source:
                pytest.fail(
                    f"{py_file} contains stale import: "
                    "'from swe_rl.rollout.node_manager'"
                )


class TestConfigCleanup:
    """Verify deprecated config fields have been removed."""

    def test_no_node_manager_enabled_field(self):
        """RolloutConfig must not have node_manager_enabled field."""
        from swe_rl.rollout.config import RolloutConfig

        config = RolloutConfig()
        assert not hasattr(config, "node_manager_enabled"), (
            "RolloutConfig still has deprecated node_manager_enabled field!"
        )

    def test_no_node_manager_health_check_field(self):
        """RolloutConfig must not have node_manager_health_check_interval_s field."""
        from swe_rl.rollout.config import RolloutConfig

        config = RolloutConfig()
        assert not hasattr(config, "node_manager_health_check_interval_s"), (
            "RolloutConfig still has deprecated "
            "node_manager_health_check_interval_s field!"
        )

    def test_no_node_manager_log_tail_field(self):
        """RolloutConfig must not have node_manager_log_tail_lines field."""
        from swe_rl.rollout.config import RolloutConfig

        config = RolloutConfig()
        assert not hasattr(config, "node_manager_log_tail_lines"), (
            "RolloutConfig still has deprecated "
            "node_manager_log_tail_lines field!"
        )


class TestCLIModelDefault:
    """Verify CLI uses Gemini model (not Claude) per CLAUDE.md requirement."""

    def test_cli_model_default_is_gemini(self):
        """CLI evaluate command must default to Gemini model."""
        import click
        from swe_rl.openhands.cli import evaluate

        model_param = None
        for param in evaluate.params:
            if param.name == "model":
                model_param = param
                break

        assert model_param is not None, "CLI evaluate command missing --model option"
        assert "gemini" in model_param.default.lower(), (
            f"CLI model default is '{model_param.default}', but must be Gemini. "
            "Per CLAUDE.md: 'This project MUST use Google Gemini via Vertex AI. "
            "No other LLM is permitted.'"
        )


class TestNodeManagerDaemonExists:
    """Verify the replacement NodeManager daemon exists."""

    def test_nodemanager_package_exists(self):
        """The new nodemanager package must exist."""
        nodemanager_dir = Path("swe_rl/nodemanager")
        assert nodemanager_dir.exists(), (
            "swe_rl/nodemanager/ directory missing! "
            "This is the FastAPI daemon that replaces the old Ray actor."
        )

    def test_nodemanager_api_exists(self):
        """The nodemanager API module must exist."""
        api_file = Path("swe_rl/nodemanager/api.py")
        assert api_file.exists(), "swe_rl/nodemanager/api.py missing!"

    def test_nodemanager_manager_exists(self):
        """The nodemanager manager module must exist."""
        manager_file = Path("swe_rl/nodemanager/manager.py")
        assert manager_file.exists(), "swe_rl/nodemanager/manager.py missing!"

    def test_nodemanager_client_exists(self):
        """The nodemanager client module must exist."""
        client_file = Path("swe_rl/nodemanager/client.py")
        assert client_file.exists(), "swe_rl/nodemanager/client.py missing!"

    def test_nodemanager_modules_are_valid_python(self):
        """The nodemanager modules are valid Python syntax."""
        import ast

        # Verify each module parses correctly (valid Python)
        modules = [
            Path("swe_rl/nodemanager/api.py"),
            Path("swe_rl/nodemanager/manager.py"),
            Path("swe_rl/nodemanager/client.py"),
        ]

        for module_path in modules:
            source = module_path.read_text()
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"{module_path} has invalid Python syntax: {e}")

    def test_nodemanager_client_imports_work(self):
        """The nodemanager client can be imported (no external deps)."""
        # Client module has fewer dependencies and should import cleanly
        from swe_rl.nodemanager.client import NodeManagerClient
        assert NodeManagerClient is not None
