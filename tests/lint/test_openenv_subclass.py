"""
Lint tests for OpenEnv subclass contracts.

Per OpenEnv spec (openenv.md), W8-RL types MUST subclass the
corresponding OpenEnv base types from openenv-core.

These tests enforce the subclassing requirements:
- W8RLAction MUST subclass openenv_core.Action
- W8RLObservation MUST subclass openenv_core.Observation
- W8RLState MUST subclass openenv_core.State
- W8RLStepResult MUST subclass openenv_core.StepResult
- W8RLEnvClient MUST subclass openenv_core.HTTPEnvClient
- W8RLEnvironment MUST subclass openenv_core.Environment
"""

import pytest


# Skip all tests if openenv-core is not installed
pytest.importorskip("openenv_core", reason="openenv-core not installed")


class TestOpenEnvModelSubclasses:
    """Test that W8-RL models subclass OpenEnv base types."""

    def test_action_subclasses_openenv_action(self):
        """W8RLAction MUST subclass openenv_core.Action."""
        from w8_rl.openenv.models import W8RLAction
        from openenv_core import Action

        assert issubclass(W8RLAction, Action), (
            "W8RLAction must subclass openenv_core.Action"
        )

    def test_observation_subclasses_openenv_observation(self):
        """W8RLObservation MUST subclass openenv_core.Observation."""
        from w8_rl.openenv.models import W8RLObservation
        from openenv_core import Observation

        assert issubclass(W8RLObservation, Observation), (
            "W8RLObservation must subclass openenv_core.Observation"
        )

    def test_state_subclasses_openenv_state(self):
        """W8RLState MUST subclass openenv_core.State."""
        from w8_rl.openenv.models import W8RLState
        from openenv_core import State

        assert issubclass(W8RLState, State), (
            "W8RLState must subclass openenv_core.State"
        )

    def test_stepresult_subclasses_openenv_stepresult(self):
        """W8RLStepResult MUST subclass openenv_core.StepResult."""
        from w8_rl.openenv.models import W8RLStepResult
        from openenv_core import StepResult

        assert issubclass(W8RLStepResult, StepResult), (
            "W8RLStepResult must subclass openenv_core.StepResult"
        )


class TestOpenEnvClientSubclass:
    """Test that W8RLEnvClient subclasses OpenEnv HTTPEnvClient."""

    def test_client_subclasses_httpenvclient(self):
        """W8RLEnvClient MUST subclass openenv_core.HTTPEnvClient."""
        from w8_rl.openenv.client import W8RLEnvClient
        from openenv_core import HTTPEnvClient

        assert issubclass(W8RLEnvClient, HTTPEnvClient), (
            "W8RLEnvClient must subclass openenv_core.HTTPEnvClient"
        )


class TestOpenEnvEnvironmentSubclass:
    """Test that W8RLEnvironment subclasses OpenEnv Environment."""

    def test_environment_subclasses_environment(self):
        """W8RLEnvironment MUST subclass openenv_core.Environment."""
        from w8_rl.openenv.server.environment import W8RLEnvironment
        from openenv_core import Environment

        assert issubclass(W8RLEnvironment, Environment), (
            "W8RLEnvironment must subclass openenv_core.Environment"
        )


class TestOpenEnvAvailabilityFlags:
    """Test that availability flags are correctly set when openenv-core is installed."""

    def test_models_openenv_available_flag(self):
        """_OPENENV_AVAILABLE flag should be True when openenv-core is installed."""
        from w8_rl.openenv.models import _OPENENV_AVAILABLE

        assert _OPENENV_AVAILABLE is True, (
            "_OPENENV_AVAILABLE should be True when openenv-core is installed"
        )

    def test_client_openenv_available_flag(self):
        """_OPENENV_CLIENT_AVAILABLE flag should be True when openenv-core is installed."""
        from w8_rl.openenv.client import _OPENENV_CLIENT_AVAILABLE

        assert _OPENENV_CLIENT_AVAILABLE is True, (
            "_OPENENV_CLIENT_AVAILABLE should be True when openenv-core is installed"
        )

    def test_environment_openenv_available_flag(self):
        """_OPENENV_ENV_AVAILABLE flag should be True when openenv-core is installed."""
        from w8_rl.openenv.server.environment import _OPENENV_ENV_AVAILABLE

        assert _OPENENV_ENV_AVAILABLE is True, (
            "_OPENENV_ENV_AVAILABLE should be True when openenv-core is installed"
        )
