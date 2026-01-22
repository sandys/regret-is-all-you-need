"""
Lint tests for ObsRef adapters.

Per CODEX-RAY-SERVE.md:
- SkyRL adapter: ObsRef → ConversationType
- OpenEnv adapter: ObsRef → W8RLObservation
- Both must preserve ObsRef fields in metadata
"""

import ast
import pytest
from pathlib import Path


def get_openenv_adapter_path() -> Path:
    """Get path to OpenEnv obsref_adapter.py."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "obsref_adapter.py"


def get_skyrl_adapter_path() -> Path:
    """Get path to SkyRL obsref_adapter.py."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "obsref_adapter.py"


class TestOpenEnvAdapter:
    """Tests for OpenEnv ObsRef adapter."""

    def test_adapter_file_exists(self):
        """OpenEnv obsref_adapter.py must exist."""
        path = get_openenv_adapter_path()
        assert path.exists(), f"OpenEnv adapter not found at {path}"

    def test_obsref_to_observation_exists(self):
        """obsref_to_observation function must exist."""
        from w8_rl.openenv.obsref_adapter import obsref_to_observation

        assert callable(obsref_to_observation)

    def test_obsref_to_observation_returns_w8rlobservation(self):
        """obsref_to_observation must return W8RLObservation."""
        from w8_rl.openenv.obsref_adapter import obsref_to_observation
        from w8_rl.openenv.models import W8RLObservation
        from w8_rl.rollout.messages import ObsRef

        obs_ref = ObsRef(
            env_id=0,
            episode_epoch=1,
            step_id=0,
            screenshot_path="/tmp/test.webp",
            url="http://localhost:8000",
        )

        result = obsref_to_observation(obs_ref)
        assert isinstance(result, W8RLObservation), (
            f"Expected W8RLObservation, got {type(result)}"
        )

    def test_obsref_fields_preserved_in_metadata(self):
        """ObsRef fields must be preserved in metadata."""
        from w8_rl.openenv.obsref_adapter import obsref_to_observation
        from w8_rl.rollout.messages import ObsRef

        obs_ref = ObsRef(
            env_id=42,
            episode_epoch=5,
            step_id=10,
            screenshot_path="/tmp/test.webp",
            url="http://example.com",
            signals={"cls_score": 0.1},
        )

        result = obsref_to_observation(obs_ref)
        metadata = result.metadata

        # Required fields
        assert metadata.get("env_id") == 42, "env_id must be preserved"
        assert metadata.get("episode_epoch") == 5, "episode_epoch must be preserved"
        assert metadata.get("step_id") == 10, "step_id must be preserved"
        assert metadata.get("screenshot_path") == "/tmp/test.webp", "screenshot_path must be preserved"
        assert metadata.get("url") == "http://example.com", "url must be preserved"
        assert metadata.get("signals") == {"cls_score": 0.1}, "signals must be preserved"


class TestSkyRLAdapter:
    """Tests for SkyRL ObsRef adapter."""

    def test_adapter_file_exists(self):
        """SkyRL obsref_adapter.py must exist."""
        path = get_skyrl_adapter_path()
        assert path.exists(), f"SkyRL adapter not found at {path}"

    def test_obsref_to_conversation_exists(self):
        """obsref_to_conversation function must exist."""
        from w8_rl.skyrl.env.obsref_adapter import obsref_to_conversation

        assert callable(obsref_to_conversation)

    def test_obsref_to_conversation_returns_list(self):
        """obsref_to_conversation must return ConversationType (List[Message])."""
        from w8_rl.skyrl.env.obsref_adapter import obsref_to_conversation
        from w8_rl.rollout.messages import ObsRef

        obs_ref = ObsRef(
            env_id=0,
            episode_epoch=1,
            step_id=0,
            screenshot_path="/tmp/test.webp",
            url="http://localhost:8000",
        )

        result = obsref_to_conversation(obs_ref)
        assert isinstance(result, list), f"Expected list, got {type(result)}"

    def test_obsref_to_conversation_returns_messages(self):
        """obsref_to_conversation must return messages with role/content."""
        from w8_rl.skyrl.env.obsref_adapter import obsref_to_conversation
        from w8_rl.rollout.messages import ObsRef

        obs_ref = ObsRef(
            env_id=0,
            episode_epoch=1,
            step_id=0,
            screenshot_path="/tmp/test.webp",
            url="http://localhost:8000",
        )

        result = obsref_to_conversation(obs_ref)

        for msg in result:
            assert isinstance(msg, dict), "Messages must be dicts"
            assert "role" in msg, "Messages must have role"
            assert "content" in msg, "Messages must have content"
            assert msg["role"] in ("user", "assistant", "system"), (
                f"Invalid role: {msg['role']}"
            )

    def test_create_system_prompt_exists(self):
        """create_system_prompt function must exist."""
        from w8_rl.skyrl.env.obsref_adapter import create_system_prompt

        assert callable(create_system_prompt)

    def test_create_system_prompt_returns_message(self):
        """create_system_prompt must return a system message."""
        from w8_rl.skyrl.env.obsref_adapter import create_system_prompt

        result = create_system_prompt(task_id="test_task")

        assert isinstance(result, dict), "Must return a dict"
        assert result.get("role") == "system", "Must be system role"
        assert "content" in result, "Must have content"


class TestAdapterConsistency:
    """Tests for consistency between adapters."""

    def test_both_adapters_import_obsref(self):
        """Both adapters must import ObsRef from messages."""
        openenv_source = get_openenv_adapter_path().read_text()
        skyrl_source = get_skyrl_adapter_path().read_text()

        assert "from w8_rl.rollout.messages import ObsRef" in openenv_source, (
            "OpenEnv adapter must import ObsRef from messages"
        )
        assert "from w8_rl.rollout.messages import ObsRef" in skyrl_source, (
            "SkyRL adapter must import ObsRef from messages"
        )

    def test_adapters_handle_empty_signals(self):
        """Adapters must handle ObsRef with empty signals."""
        from w8_rl.openenv.obsref_adapter import obsref_to_observation
        from w8_rl.skyrl.env.obsref_adapter import obsref_to_conversation
        from w8_rl.rollout.messages import ObsRef

        obs_ref = ObsRef(
            env_id=0,
            episode_epoch=1,
            step_id=0,
            screenshot_path="",
            url="",
            signals={},
        )

        # Should not raise
        openenv_result = obsref_to_observation(obs_ref)
        skyrl_result = obsref_to_conversation(obs_ref)

        assert openenv_result is not None
        assert skyrl_result is not None
