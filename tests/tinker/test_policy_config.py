"""
Unit tests for policy configuration loader.
"""

import json
import tempfile
from pathlib import Path

import pytest

from w8_rl.tinker.policy_config import (
    PolicyConfig,
    create_policy_template,
    list_policies,
    load_policy,
)


class TestPolicyConfig:
    """Tests for PolicyConfig class."""

    def test_init_minimal(self):
        """Test initialization with minimal config."""
        config = {"name": "test"}
        policy = PolicyConfig(config)

        assert policy.name == "test"
        assert policy.version == "1.0.0"
        assert policy.task_type == "unknown"

    def test_init_full(self):
        """Test initialization with full config."""
        config = {
            "name": "design2code",
            "version": "2.0.0",
            "description": "Test policy",
            "task_type": "design2code",
            "model": {
                "name": "Qwen/Qwen3-4B",
                "max_tokens": 4096,
                "temperature": 0.5,
            },
            "prompts": {
                "system": "You are a web developer.",
                "user_template": "Generate HTML for: {problem_statement}",
            },
            "training": {
                "group_size": 8,
                "hard_task_bias": 0.8,
            },
        }
        policy = PolicyConfig(config)

        assert policy.name == "design2code"
        assert policy.version == "2.0.0"
        assert policy.task_type == "design2code"
        assert policy.model.name == "Qwen/Qwen3-4B"
        assert policy.model.max_tokens == 4096
        assert policy.model.temperature == 0.5
        assert policy.training.group_size == 8
        assert policy.training.hard_task_bias == 0.8

    def test_get_system_prompt(self):
        """Test getting system prompt."""
        config = {
            "prompts": {
                "system": "You are an expert.",
            }
        }
        policy = PolicyConfig(config)
        assert policy.get_system_prompt() == "You are an expert."

    def test_get_user_template(self):
        """Test getting user template."""
        config = {
            "prompts": {
                "user_template": "Task: {problem_statement}",
            }
        }
        policy = PolicyConfig(config)
        assert policy.get_user_template() == "Task: {problem_statement}"

    def test_format_user_prompt(self):
        """Test formatting user prompt with metadata."""
        config = {
            "prompts": {
                "user_template": "Fix: {problem_statement}\nTests: {fail_to_pass}",
            }
        }
        policy = PolicyConfig(config)

        metadata = {
            "problem_statement": "Bug in function X",
            "fail_to_pass": "[test_x]",
        }
        result = policy.format_user_prompt(metadata)

        assert "Bug in function X" in result
        assert "[test_x]" in result

    def test_format_action(self):
        """Test action formatting."""
        config = {"action": {"tag": "action"}}
        policy = PolicyConfig(config)

        action = policy.format_action("submit", content="<html></html>")
        assert action == '<action>{"type": "submit", "content": "<html></html>"}</action>'

    def test_parse_action_json(self):
        """Test parsing JSON action."""
        config = {}
        policy = PolicyConfig(config)

        output = '<action>{"type": "submit", "content": "test"}</action>'
        action = policy.parse_action(output)

        assert action is not None
        assert action["type"] == "submit"
        assert action["content"] == "test"

    def test_parse_action_html_fallback(self):
        """Test HTML fallback parsing."""
        config = {"action": {"fallback": {"enabled": True}}}
        policy = PolicyConfig(config)

        output = "<action><html><body>Hello</body></html></action>"
        action = policy.parse_action(output)

        assert action is not None
        assert action["type"] == "submit"
        assert "<html>" in action["content"]

    def test_parse_action_invalid(self):
        """Test parsing invalid action."""
        config = {}
        policy = PolicyConfig(config)

        action = policy.parse_action("no action here")
        assert action is None

    def test_get_reward_weights_simple(self):
        """Test getting simple reward weights."""
        config = {
            "rewards": {
                "weights": {
                    "clip": 0.5,
                    "text": 0.5,
                }
            }
        }
        policy = PolicyConfig(config)

        weights = policy.get_reward_weights()
        assert weights["clip"] == 0.5
        assert weights["text"] == 0.5

    def test_get_reward_weights_split(self):
        """Test getting split reward weights (with/without tests)."""
        config = {
            "rewards": {
                "weights": {
                    "with_tests": {"test": 0.5, "rubric": 0.5},
                    "execution_free": {"rubric": 1.0},
                }
            }
        }
        policy = PolicyConfig(config)

        with_tests = policy.get_reward_weights(has_tests=True)
        assert with_tests["test"] == 0.5

        without_tests = policy.get_reward_weights(has_tests=False)
        assert without_tests["rubric"] == 1.0


class TestLoadPolicy:
    """Tests for load_policy function."""

    def test_load_by_path(self, tmp_path):
        """Test loading policy by file path."""
        policy_file = tmp_path / "test_policy.json"
        policy_file.write_text(json.dumps({
            "name": "test",
            "task_type": "test",
        }))

        policy = load_policy(str(policy_file))
        assert policy.name == "test"

    def test_load_by_name(self, tmp_path):
        """Test loading policy by name."""
        policy_dir = tmp_path / "mytest"
        policy_dir.mkdir()
        (policy_dir / "policy.json").write_text(json.dumps({
            "name": "mytest",
            "task_type": "test",
        }))

        policy = load_policy("mytest", policies_dir=tmp_path)
        assert policy.name == "mytest"

    def test_load_not_found(self, tmp_path):
        """Test loading non-existent policy."""
        with pytest.raises(FileNotFoundError):
            load_policy("nonexistent", policies_dir=tmp_path)


class TestListPolicies:
    """Tests for list_policies function."""

    def test_list_empty(self, tmp_path):
        """Test listing from empty directory."""
        policies = list_policies(tmp_path)
        assert policies == []

    def test_list_policies(self, tmp_path):
        """Test listing multiple policies."""
        # Create policy directories
        (tmp_path / "alpha").mkdir()
        (tmp_path / "alpha" / "policy.json").write_text("{}")
        (tmp_path / "beta").mkdir()
        (tmp_path / "beta" / "policy.json").write_text("{}")

        policies = list_policies(tmp_path)
        assert policies == ["alpha", "beta"]


class TestCreatePolicyTemplate:
    """Tests for create_policy_template function."""

    def test_create_template(self, tmp_path):
        """Test creating policy template."""
        policy_path = create_policy_template(
            name="newpolicy",
            task_type="custom",
            output_dir=tmp_path / "newpolicy",
        )

        assert policy_path.exists()
        with open(policy_path) as f:
            config = json.load(f)

        assert config["name"] == "newpolicy"
        assert config["task_type"] == "custom"
        assert "model" in config
        assert "prompts" in config
        assert "training" in config


class TestRealPolicies:
    """Tests for the actual policies in the repository."""

    @pytest.fixture
    def policies_dir(self):
        """Get the real policies directory."""
        return Path(__file__).parent.parent.parent / "policies"

    def test_design2code_policy_exists(self, policies_dir):
        """Test that design2code policy exists and is valid."""
        if not policies_dir.exists():
            pytest.skip("Policies directory not found")

        policy = load_policy("design2code", policies_dir=policies_dir)

        assert policy.name == "design2code"
        assert policy.task_type == "design2code"
        assert policy.model.max_tokens >= 4096
        assert "submit" in policy.get_system_prompt().lower() or "action" in policy.get_system_prompt().lower()

    def test_swebench_policy_exists(self, policies_dir):
        """Test that swebench policy exists and is valid."""
        if not policies_dir.exists():
            pytest.skip("Policies directory not found")

        policy = load_policy("swebench", policies_dir=policies_dir)

        assert policy.name == "swebench"
        assert policy.task_type == "swe-bench"
        assert policy.training.max_steps_per_episode > 1  # SWE-bench is multi-step
        assert "navigate" in policy.get_system_prompt().lower() or "fix" in policy.get_system_prompt().lower()
