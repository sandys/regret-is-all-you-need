"""
Lint tests for SkyRL interface compliance.

Verifies critical defaults and interface contracts.
"""

import inspect
from dataclasses import is_dataclass

import pytest


class TestDockerNetworkDefault:
    """Tests for docker_network default value."""

    def test_default_docker_network_constant(self):
        """DEFAULT_DOCKER_NETWORK must be ray-w8-rl."""
        from w8_rl.skyrl.env.openenv_wrapper import DEFAULT_DOCKER_NETWORK
        assert DEFAULT_DOCKER_NETWORK == "ray-w8-rl"

    def test_from_instance_default_network(self):
        """SWEBenchOpenEnv.from_instance default docker_network is ray-w8-rl."""
        from w8_rl.skyrl.env.openenv_wrapper import SWEBenchOpenEnv

        sig = inspect.signature(SWEBenchOpenEnv.from_instance)
        default = sig.parameters["docker_network"].default

        assert default == "ray-w8-rl", (
            f"docker_network default is '{default}', must be 'ray-w8-rl' per CLAUDE.md"
        )

    def test_from_docker_image_default_network(self):
        """SWEBenchOpenEnv.from_docker_image default docker_network is ray-w8-rl."""
        from w8_rl.skyrl.env.openenv_wrapper import SWEBenchOpenEnv

        sig = inspect.signature(SWEBenchOpenEnv.from_docker_image)
        default = sig.parameters["docker_network"].default

        assert default == "ray-w8-rl", (
            f"docker_network default is '{default}', must be 'ray-w8-rl' per CLAUDE.md"
        )

    def test_swebenchskyrlenv_default_network(self):
        """SWEBenchSkyRLEnv default docker_network is ray-w8-rl."""
        from w8_rl.skyrl.env.swe_bench_env import SWEBenchSkyRLEnv

        sig = inspect.signature(SWEBenchSkyRLEnv.__init__)
        default = sig.parameters["docker_network"].default

        assert default == "ray-w8-rl", (
            f"docker_network default is '{default}', must be 'ray-w8-rl' per CLAUDE.md"
        )


class TestBaseTextEnvStepOutput:
    """Tests for BaseTextEnvStepOutput type."""

    def test_is_not_dataclass(self):
        """BaseTextEnvStepOutput must NOT be a dataclass."""
        from w8_rl.skyrl.env import BaseTextEnvStepOutput

        assert not is_dataclass(BaseTextEnvStepOutput), (
            "BaseTextEnvStepOutput must be TypedDict, not dataclass"
        )

    def test_is_typeddict(self):
        """BaseTextEnvStepOutput must be a TypedDict."""
        from w8_rl.skyrl.env import BaseTextEnvStepOutput

        # TypedDict instances are dicts
        result = BaseTextEnvStepOutput(
            observations=[],
            reward=0.0,
            done=False,
        )
        assert isinstance(result, dict), (
            "BaseTextEnvStepOutput must be TypedDict (dict subclass)"
        )


class TestBaseTextEnvInterface:
    """Tests for BaseTextEnv interface requirements."""

    def test_has_turns_attribute(self):
        """BaseTextEnv must set self.turns in __init__."""
        from w8_rl.skyrl.env import BaseTextEnv

        # Check __init__ source for self.turns assignment
        source = inspect.getsource(BaseTextEnv.__init__)
        assert "self.turns" in source, (
            "BaseTextEnv.__init__ must set self.turns per SkyRL spec"
        )

    def test_has_max_turns_attribute(self):
        """BaseTextEnv must set self.max_turns in __init__."""
        from w8_rl.skyrl.env import BaseTextEnv

        source = inspect.getsource(BaseTextEnv.__init__)
        assert "self.max_turns" in source, (
            "BaseTextEnv.__init__ must set self.max_turns per SkyRL spec"
        )

    def test_has_get_metrics(self):
        """BaseTextEnv must have get_metrics() method."""
        from w8_rl.skyrl.env import BaseTextEnv

        assert hasattr(BaseTextEnv, "get_metrics"), (
            "BaseTextEnv must have get_metrics() method per SkyRL spec"
        )
        assert callable(getattr(BaseTextEnv, "get_metrics")), (
            "get_metrics must be callable"
        )

    def test_has_init_tool_groups(self):
        """BaseTextEnv must have init_tool_groups() method."""
        from w8_rl.skyrl.env import BaseTextEnv

        assert hasattr(BaseTextEnv, "init_tool_groups"), (
            "BaseTextEnv must have init_tool_groups() method per SkyRL spec"
        )


class TestConversationType:
    """Tests for ConversationType compliance."""

    def test_init_accepts_conversationtype(self):
        """BaseTextEnv.init must accept ConversationType parameter."""
        from w8_rl.skyrl.env import BaseTextEnv

        sig = inspect.signature(BaseTextEnv.init)
        params = list(sig.parameters.keys())

        # First param is self, second should be prompt
        assert len(params) >= 2, "init() must have at least self and prompt params"
        assert params[1] == "prompt", (
            f"init() second param should be 'prompt', got '{params[1]}'"
        )


class TestOpenEnvModels:
    """Tests for OpenEnv model compliance."""

    def test_models_use_pydantic(self):
        """OpenEnv models must use pydantic BaseModel."""
        from w8_rl.openenv.models import (
            W8RLAction,
            W8RLObservation,
            W8RLStepResult,
            W8RLState,
        )

        # pydantic v2 BaseModel has model_dump method
        for model in [W8RLAction, W8RLObservation, W8RLStepResult, W8RLState]:
            assert hasattr(model, "model_dump"), (
                f"{model.__name__} must be pydantic BaseModel (have model_dump)"
            )

    def test_action_has_to_dict(self):
        """W8RLAction must have to_dict() method."""
        from w8_rl.openenv.models import W8RLAction

        assert hasattr(W8RLAction, "to_dict"), (
            "W8RLAction must have to_dict() method for conversion"
        )


class TestOpenEnvYaml:
    """Tests for openenv.yaml compliance."""

    def test_openenv_yaml_exists(self):
        """openenv.yaml must exist in w8_rl/openenv/."""
        from pathlib import Path

        yaml_path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "openenv.yaml"
        assert yaml_path.exists(), (
            f"openenv.yaml must exist at {yaml_path}"
        )

    def test_openenv_yaml_schema(self):
        """openenv.yaml must have correct schema."""
        from pathlib import Path
        import yaml

        yaml_path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "openenv.yaml"

        with open(yaml_path) as f:
            config = yaml.safe_load(f)

        # Required fields per OpenEnv spec
        assert config.get("spec_version") == 1, "spec_version must be 1 (integer)"
        assert config.get("name") == "w8-rl", "name must be 'w8-rl'"
        assert config.get("type") == "space", "type must be 'space'"
        assert config.get("runtime") == "fastapi", "runtime must be 'fastapi'"
        assert config.get("app") == "server.app:app", "app must be 'server.app:app'"
        assert config.get("port") == 8000, "port must be 8000"
