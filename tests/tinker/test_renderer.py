"""Tests for W8RLRenderer."""

import json
import pytest
from unittest.mock import MagicMock

from w8_rl.tinker.renderer import W8RLRenderer


class MockObsRef:
    """Mock ObsRef for testing."""

    def __init__(
        self,
        env_id: int = 0,
        episode_epoch: int = 1,
        step_id: int = 0,
        screenshot_path: str = "/tmp/screenshot.png",
        url: str = "http://localhost:8000",
        signals: dict = None,
    ):
        self.env_id = env_id
        self.episode_epoch = episode_epoch
        self.step_id = step_id
        self.screenshot_path = screenshot_path
        self.url = url
        self.signals = signals or {}


class TestW8RLRendererTokensToAction:
    """Tests for tokens_to_action method."""

    def test_wraps_raw_text_in_action_tags(self):
        """Raw text should be wrapped in action tags."""
        renderer = W8RLRenderer(tokenizer=None)
        result = renderer.tokens_to_action([1, 2, 3])

        assert result.startswith("<action>")
        assert result.endswith("</action>")
        assert '"type"' in result or "'type'" in result
        assert "submit" in result

    def test_preserves_already_wrapped_action(self):
        """Already wrapped actions should be preserved."""
        renderer = W8RLRenderer(tokenizer=None)

        # Create a mock tokenizer that returns wrapped action
        mock_tokenizer = MagicMock()
        mock_tokenizer.decode.return_value = '<action>{"type":"submit","content":"test"}</action>'
        renderer._tokenizer = mock_tokenizer

        result = renderer.tokens_to_action([1, 2, 3])

        assert result == '<action>{"type":"submit","content":"test"}</action>'

    def test_wraps_json_in_action_tags(self):
        """Raw JSON should be wrapped in action tags."""
        renderer = W8RLRenderer(tokenizer=None)

        mock_tokenizer = MagicMock()
        mock_tokenizer.decode.return_value = '{"type":"submit","content":"<html></html>"}'
        renderer._tokenizer = mock_tokenizer

        result = renderer.tokens_to_action([1, 2, 3])

        assert result.startswith("<action>")
        assert result.endswith("</action>")
        # The JSON should be preserved inside
        assert "submit" in result

    def test_submit_type_is_included(self):
        """Submit type should be included for Design2Code."""
        renderer = W8RLRenderer(tokenizer=None)
        result = renderer.tokens_to_action([1, 2, 3])

        # Parse the inner JSON
        inner = result.replace("<action>", "").replace("</action>", "")
        data = json.loads(inner)
        assert data["type"] == "submit"

    def test_content_field_is_included(self):
        """Content field should be included."""
        renderer = W8RLRenderer(tokenizer=None)
        result = renderer.tokens_to_action([1, 2, 3])

        inner = result.replace("<action>", "").replace("</action>", "")
        data = json.loads(inner)
        assert "content" in data

    def test_handles_partial_action_tag(self):
        """Partial action tag should be completed."""
        renderer = W8RLRenderer(tokenizer=None)

        mock_tokenizer = MagicMock()
        mock_tokenizer.decode.return_value = '<action>{"type":"submit","content":"test"}'
        renderer._tokenizer = mock_tokenizer

        result = renderer.tokens_to_action([1, 2, 3])

        assert result.endswith("</action>")


class TestW8RLRendererObsrefToObservation:
    """Tests for obsref_to_observation method."""

    def test_builds_messages_with_system_prompt(self):
        """Should build messages with system prompt."""
        renderer = W8RLRenderer(tokenizer=None)

        obs_ref = MockObsRef(url="http://localhost:8000")
        task_payload = {
            "problem_statement": "Generate HTML",
            "reference_image": "",
        }

        result = renderer.obsref_to_observation(obs_ref, task_payload)

        # Without tokenizer, returns dict with messages
        assert "messages" in result
        messages = result["messages"]
        assert len(messages) >= 2
        assert messages[0]["role"] == "system"

    def test_includes_problem_statement(self):
        """Problem statement should be included in system prompt."""
        renderer = W8RLRenderer(tokenizer=None)

        obs_ref = MockObsRef()
        task_payload = {
            "problem_statement": "Custom task description",
            "reference_image": "",
        }

        result = renderer.obsref_to_observation(obs_ref, task_payload)
        messages = result["messages"]
        system_content = messages[0]["content"]

        assert "Custom task description" in system_content

    def test_includes_url_in_user_message(self):
        """Current URL should be included in user message."""
        renderer = W8RLRenderer(tokenizer=None)

        obs_ref = MockObsRef(url="http://example.com:8000/page")
        task_payload = {
            "problem_statement": "",
            "reference_image": "",
        }

        result = renderer.obsref_to_observation(obs_ref, task_payload)
        messages = result["messages"]
        user_content = messages[1]["content"]

        assert "http://example.com:8000/page" in user_content

    def test_with_tokenizer_returns_tokens(self):
        """With tokenizer, should return tokenized output."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = [1, 2, 3, 4, 5]

        renderer = W8RLRenderer(tokenizer=mock_tokenizer)

        obs_ref = MockObsRef()
        task_payload = {"problem_statement": "", "reference_image": ""}

        result = renderer.obsref_to_observation(obs_ref, task_payload)

        # Should call apply_chat_template
        mock_tokenizer.apply_chat_template.assert_called_once()

        # Result should contain tokens (dict fallback) or chunks (tinker.ModelInput)
        assert "tokens" in result or hasattr(result, "chunks")


class TestW8RLRendererBuildMessages:
    """Tests for _build_messages method."""

    def test_returns_list_of_messages(self):
        """Should return list of message dicts."""
        renderer = W8RLRenderer(tokenizer=None)

        obs_ref = MockObsRef()
        task_payload = {"problem_statement": "", "reference_image": ""}

        messages = renderer._build_messages(obs_ref, task_payload)

        assert isinstance(messages, list)
        assert len(messages) >= 2
        for msg in messages:
            assert "role" in msg
            assert "content" in msg

    def test_first_message_is_system(self):
        """First message should be system role."""
        renderer = W8RLRenderer(tokenizer=None)

        obs_ref = MockObsRef()
        task_payload = {"problem_statement": "", "reference_image": ""}

        messages = renderer._build_messages(obs_ref, task_payload)

        assert messages[0]["role"] == "system"

    def test_second_message_is_user(self):
        """Second message should be user role."""
        renderer = W8RLRenderer(tokenizer=None)

        obs_ref = MockObsRef()
        task_payload = {"problem_statement": "", "reference_image": ""}

        messages = renderer._build_messages(obs_ref, task_payload)

        assert messages[1]["role"] == "user"
