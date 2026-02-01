"""
Policy configuration loader for Tinker RL training.

Policies define the prompt templates, action formats, and training hyperparameters
for different task types (Design2Code, SWE-bench, etc.).

Usage:
    from w8_rl.tinker.policy_config import load_policy, PolicyConfig

    # Load a policy
    policy = load_policy("design2code")
    # or
    policy = load_policy("policies/design2code/policy.json")

    # Use in training
    system_prompt = policy.get_system_prompt()
    user_prompt = policy.format_user_prompt(task_metadata)
    action = policy.parse_action(model_output)
"""

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default policies directory (relative to project root)
DEFAULT_POLICIES_DIR = Path(__file__).parent.parent.parent / "policies"


@dataclass
class ModelConfig:
    """Model configuration from policy."""

    name: str = "Qwen/Qwen3-4B-Instruct-2507"
    max_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.95
    stop_sequences: list[str] = field(default_factory=lambda: ["</action>"])


@dataclass
class TrainingConfig:
    """Training hyperparameters from policy."""

    group_size: int = 4
    batch_size: int = 8
    learning_rate: float = 4e-5
    lora_rank: int = 32
    max_steps_per_episode: int = 30
    normalize_advantages: bool = True
    hard_task_bias: float = 0.7
    hard_threshold: int = 5
    rollout_timeout: int = 300


@dataclass
class RewardConfig:
    """Reward configuration from policy."""

    type: str = "design2code_ground_truth"
    weights: dict[str, Any] = field(default_factory=dict)
    normalize: bool = True


@dataclass
class ActionConfig:
    """Action format configuration from policy."""

    format: str = "json_tagged"
    tag: str = "action"
    schema: dict[str, Any] = field(default_factory=dict)
    fallback_enabled: bool = True


class PolicyConfig:
    """
    Policy configuration for Tinker RL training.

    A policy defines:
    - Model settings (name, max_tokens, temperature)
    - Prompt templates (system, user, few-shot examples)
    - Action format (JSON schema, tags)
    - Training hyperparameters (GRPO settings)
    - Reward configuration (weights, signals)
    """

    def __init__(self, config: dict[str, Any], policy_dir: Path | None = None):
        """
        Initialize policy from config dict.

        Args:
            config: Policy configuration dictionary
            policy_dir: Directory containing the policy (for relative paths)
        """
        self._config = config
        self._policy_dir = policy_dir

        # Parse sub-configs
        self.name: str = config.get("name", "unnamed")
        self.version: str = config.get("version", "1.0.0")
        self.description: str = config.get("description", "")
        self.task_type: str = config.get("task_type", "unknown")

        # Model config
        model_cfg = config.get("model", {})
        self.model = ModelConfig(
            name=model_cfg.get("name", "Qwen/Qwen3-4B-Instruct-2507"),
            max_tokens=model_cfg.get("max_tokens", 8192),
            temperature=model_cfg.get("temperature", 0.7),
            top_p=model_cfg.get("top_p", 0.95),
            stop_sequences=model_cfg.get("stop_sequences", ["</action>"]),
        )

        # Prompts
        self._prompts = config.get("prompts", {})

        # Action config
        action_cfg = config.get("action", {})
        self.action = ActionConfig(
            format=action_cfg.get("format", "json_tagged"),
            tag=action_cfg.get("tag", "action"),
            schema=action_cfg.get("schema", {}),
            fallback_enabled=action_cfg.get("fallback", {}).get("enabled", True),
        )

        # Training config
        train_cfg = config.get("training", {})
        self.training = TrainingConfig(
            group_size=train_cfg.get("group_size", 4),
            batch_size=train_cfg.get("batch_size", 8),
            learning_rate=train_cfg.get("learning_rate", 4e-5),
            lora_rank=train_cfg.get("lora_rank", 32),
            max_steps_per_episode=train_cfg.get("max_steps_per_episode", 30),
            normalize_advantages=train_cfg.get("normalize_advantages", True),
            hard_task_bias=train_cfg.get("hard_task_bias", 0.7),
            hard_threshold=train_cfg.get("hard_threshold", 5),
            rollout_timeout=train_cfg.get("rollout_timeout", 300),
        )

        # Reward config
        reward_cfg = config.get("rewards", {})
        self.rewards = RewardConfig(
            type=reward_cfg.get("type", "design2code_ground_truth"),
            weights=reward_cfg.get("weights", {}),
            normalize=reward_cfg.get("normalize", True),
        )

    def get_system_prompt(self) -> str:
        """Get the system prompt for this policy."""
        return self._prompts.get("system", "")

    def get_user_template(self) -> str:
        """Get the user prompt template."""
        return self._prompts.get("user_template", "{problem_statement}")

    def get_few_shot_examples(self) -> list[dict[str, str]]:
        """Get few-shot examples for this policy."""
        return self._prompts.get("few_shot_examples", [])

    def format_user_prompt(self, task_metadata: dict[str, Any]) -> str:
        """
        Format the user prompt with task metadata.

        Args:
            task_metadata: Task metadata dict with problem_statement, etc.

        Returns:
            Formatted user prompt string
        """
        template = self.get_user_template()

        # Extract fields from metadata
        fields = {
            "problem_statement": task_metadata.get("problem_statement", ""),
            "fail_to_pass": task_metadata.get("fail_to_pass", "[]"),
            "pass_to_pass": task_metadata.get("pass_to_pass", "[]"),
            "instance_id": task_metadata.get("instance_id", ""),
            "task_type": task_metadata.get("task_type", ""),
        }

        # Format template (handle missing fields gracefully)
        try:
            return template.format(**fields)
        except KeyError as e:
            logger.warning(f"Missing field in user template: {e}")
            return template

    def format_action(self, action_type: str, **params: Any) -> str:
        """
        Format an action string.

        Args:
            action_type: Action type (submit, navigate, click, etc.)
            **params: Action parameters

        Returns:
            Formatted action string like '<action>{"type":"submit",...}</action>'
        """
        action_dict = {"type": action_type, **params}
        return f"<{self.action.tag}>{json.dumps(action_dict)}</{self.action.tag}>"

    def parse_action(self, model_output: str) -> dict[str, Any] | None:
        """
        Parse an action from model output.

        Args:
            model_output: Raw model output string

        Returns:
            Parsed action dict or None if parsing fails
        """
        import re

        # Try tagged format first: <action>...</action>
        tag = self.action.tag
        pattern = rf"<{tag}>(.*?)</{tag}>"
        match = re.search(pattern, model_output, re.DOTALL)

        if match:
            content = match.group(1).strip()

            # Try to parse as JSON
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                # Fallback: if content looks like HTML, wrap as submit
                if self.action.fallback_enabled and content.startswith("<"):
                    return {"type": "submit", "content": content}

        # Try raw JSON as fallback
        try:
            # Find JSON object in output
            json_match = re.search(r"\{[^{}]*\}", model_output)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

        return None

    def get_reward_weights(self, has_tests: bool = True) -> dict[str, float]:
        """
        Get reward weights for this policy.

        Args:
            has_tests: Whether tests are available for this task

        Returns:
            Dict of signal_name -> weight
        """
        weights = self.rewards.weights

        # SWE-bench style with with_tests/execution_free split
        if "with_tests" in weights and "execution_free" in weights:
            return weights["with_tests"] if has_tests else weights["execution_free"]

        # Simple flat weights
        return weights

    def to_dict(self) -> dict[str, Any]:
        """Convert policy to dictionary."""
        return self._config

    def __repr__(self) -> str:
        return f"PolicyConfig(name={self.name!r}, task_type={self.task_type!r})"


def load_policy(
    policy_name_or_path: str,
    policies_dir: Path | str | None = None,
) -> PolicyConfig:
    """
    Load a policy configuration.

    Args:
        policy_name_or_path: Either:
            - Policy name (e.g., "design2code", "swebench")
            - Full path to policy.json file

        policies_dir: Base directory for policies (default: project/policies/)

    Returns:
        PolicyConfig instance

    Raises:
        FileNotFoundError: If policy file doesn't exist
        json.JSONDecodeError: If policy file is invalid JSON

    Examples:
        # Load by name
        policy = load_policy("design2code")

        # Load by path
        policy = load_policy("policies/custom/policy.json")

        # Load from custom directory
        policy = load_policy("myconfig", policies_dir="/path/to/policies")
    """
    # Determine the policy file path
    if os.path.isfile(policy_name_or_path):
        policy_path = Path(policy_name_or_path)
    else:
        # Treat as policy name, look in policies directory
        if policies_dir is None:
            policies_dir = DEFAULT_POLICIES_DIR
        else:
            policies_dir = Path(policies_dir)

        # Try: policies/{name}/policy.json
        policy_path = policies_dir / policy_name_or_path / "policy.json"

        if not policy_path.exists():
            # Try: policies/{name}.json
            policy_path = policies_dir / f"{policy_name_or_path}.json"

    if not policy_path.exists():
        raise FileNotFoundError(
            f"Policy not found: {policy_name_or_path}\n"
            f"Looked in: {policy_path}\n"
            f"Available policies: {list_policies(policies_dir)}"
        )

    logger.info(f"Loading policy from: {policy_path}")

    with open(policy_path) as f:
        config = json.load(f)

    return PolicyConfig(config, policy_dir=policy_path.parent)


def list_policies(policies_dir: Path | str | None = None) -> list[str]:
    """
    List available policy names.

    Args:
        policies_dir: Base directory for policies

    Returns:
        List of policy names
    """
    if policies_dir is None:
        policies_dir = DEFAULT_POLICIES_DIR
    else:
        policies_dir = Path(policies_dir)

    if not policies_dir.exists():
        return []

    policies = []
    for item in policies_dir.iterdir():
        if item.is_dir() and (item / "policy.json").exists():
            policies.append(item.name)
        elif item.is_file() and item.suffix == ".json":
            policies.append(item.stem)

    return sorted(policies)


def create_policy_template(
    name: str,
    task_type: str,
    output_dir: Path | str | None = None,
) -> Path:
    """
    Create a new policy template.

    Args:
        name: Policy name
        task_type: Task type (design2code, swe-bench, etc.)
        output_dir: Output directory (default: policies/{name}/)

    Returns:
        Path to created policy.json
    """
    if output_dir is None:
        output_dir = DEFAULT_POLICIES_DIR / name
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    template = {
        "name": name,
        "version": "1.0.0",
        "description": f"Policy for {task_type} tasks",
        "task_type": task_type,
        "model": {
            "name": "Qwen/Qwen3-4B-Instruct-2507",
            "max_tokens": 8192,
            "temperature": 0.7,
            "top_p": 0.95,
            "stop_sequences": ["</action>"],
        },
        "prompts": {
            "system": "You are an AI assistant. Output actions in <action>{...}</action> tags.",
            "user_template": "{problem_statement}",
            "few_shot_examples": [],
        },
        "action": {
            "format": "json_tagged",
            "tag": "action",
            "schema": {
                "type": "object",
                "required": ["type"],
                "properties": {
                    "type": {"type": "string"},
                },
            },
        },
        "training": {
            "group_size": 4,
            "batch_size": 8,
            "learning_rate": 4e-5,
            "lora_rank": 32,
            "max_steps_per_episode": 30,
            "hard_task_bias": 0.7,
            "hard_threshold": 5,
        },
        "rewards": {
            "type": "custom",
            "weights": {},
        },
    }

    policy_path = output_dir / "policy.json"
    with open(policy_path, "w") as f:
        json.dump(template, f, indent=2)

    logger.info(f"Created policy template: {policy_path}")
    return policy_path
