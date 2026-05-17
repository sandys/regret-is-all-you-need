"""
Configuration management for W8-RL.

Supports loading from environment variables and YAML config files.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import yaml


OPENENV_BASE_URL: str = os.environ.get("W8RL_OPENENV_URL", "http://localhost:8000")


@dataclass
class LLMConfig:
    """Configuration for the LLM (Gemini via Vertex AI)."""

    model: str = "gemini-2.5-pro"
    max_tokens: int = 4096
    temperature: float = 0.0
    # GCP configuration
    gcp_project: Optional[str] = None
    gcp_location: str = "global"
    credentials_path: Optional[str] = None

    def __init__(self, **kwargs):
        """Allow extra arguments for forward compatibility."""
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            elif k == "credentials":
                # Backwards compatibility for 'credentials' field -> credentials_path
                self.credentials_path = v

    def __post_init__(self):
        # Load credentials path from environment if not provided
        if self.credentials_path is None:
            self.credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

        # Auto-extract project ID from service account JSON if not provided
        if self.gcp_project is None and self.credentials_path:
            self.gcp_project = self._extract_project_from_credentials()

    def _extract_project_from_credentials(self) -> Optional[str]:
        """Extract project_id from service account JSON file."""
        import json
        import logging
        if self.credentials_path and Path(self.credentials_path).exists():
            try:
                with open(self.credentials_path) as f:
                    creds = json.load(f)
                    return creds.get("project_id")
            except Exception as e:
                logging.getLogger(__name__).warning(f"Failed to read project_id from credentials: {e}")
        return None


@dataclass
class CDPConfig:
    """Configuration for CDP (Chrome DevTools Protocol)."""

    url: str = "http://localhost:9224"
    max_retries: int = 5  # Reduced from 30 to fail fast on unresponsive browser
    initial_delay: float = 1.0
    max_delay: float = 10.0
    desktop_mode: bool = True
    viewport_width: int = 1280
    viewport_height: int = 720


@dataclass
class DockerConfig:
    """Configuration for Docker containers."""

    network: str = "griddly-ray-w8-rl"
    image_prefix: str = "w8-rl-task"
    android_container: str = "griddly-android-world"


@dataclass
class EnvironmentConfig:
    """Configuration for the RL environment."""

    max_steps: int = 30
    timeout_seconds: int = 600
    exec_timeout_seconds: int = 300  # 5 min timeout for exec commands
    wait_after_action: float = 2.0
    capture_screenshots: bool = True


@dataclass
class RewardConfig:
    """Configuration for reward computation."""

    test_weight: float = 0.5
    visual_weight: float = 0.5
    mode: str = "weighted"  # "weighted", "multiplicative", "hierarchical"
    success_threshold: float = 0.9


@dataclass
class CollectionConfig:
    """Configuration for trajectory collection."""

    output_dir: str = "trajectories"
    save_screenshots: bool = True
    save_intermediate: bool = True  # Save after each step


@dataclass
class Config:
    """
    Main configuration for W8-RL.

    Can be loaded from environment variables or YAML files.
    """

    llm: LLMConfig = field(default_factory=LLMConfig)
    cdp: CDPConfig = field(default_factory=CDPConfig)
    docker: DockerConfig = field(default_factory=DockerConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    collection: CollectionConfig = field(default_factory=CollectionConfig)

    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """
        Load configuration from a YAML file.

        Args:
            path: Path to YAML config file

        Returns:
            Config object
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict) -> "Config":
        """
        Load configuration from a dictionary.

        Args:
            data: Configuration dictionary

        Returns:
            Config object
        """
        config = cls()

        if "llm" in data:
            config.llm = LLMConfig(**data["llm"])

        if "cdp" in data:
            config.cdp = CDPConfig(**data["cdp"])

        if "docker" in data:
            config.docker = DockerConfig(**data["docker"])

        if "environment" in data:
            config.environment = EnvironmentConfig(**data["environment"])

        if "reward" in data:
            config.reward = RewardConfig(**data["reward"])

        if "collection" in data:
            config.collection = CollectionConfig(**data["collection"])

        if "log_level" in data:
            config.log_level = data["log_level"]

        return config

    @classmethod
    def from_env(cls) -> "Config":
        """
        Load configuration from environment variables.

        Environment variables are prefixed with W8_RL_.

        Returns:
            Config object
        """
        config = cls()

        # LLM config (Gemini via Vertex AI)
        # Note: gcp_project is auto-extracted from credentials file in __post_init__
        if model := os.getenv("W8_RL_LLM_MODEL"):
            config.llm.model = model

        # CDP config
        if cdp_url := os.getenv("CDP_URL"):
            config.cdp.url = cdp_url
        if desktop := os.getenv("CHROME_DESKTOP_MODE"):
            config.cdp.desktop_mode = desktop == "1"

        # Docker config
        if network := os.getenv("DOCKER_NETWORK"):
            config.docker.network = network

        # Environment config
        if max_steps := os.getenv("W8_RL_MAX_STEPS"):
            config.environment.max_steps = int(max_steps)
        if timeout := os.getenv("W8_RL_TIMEOUT"):
            config.environment.timeout_seconds = int(timeout)

        # Reward config
        if test_weight := os.getenv("W8_RL_TEST_WEIGHT"):
            config.reward.test_weight = float(test_weight)

        # Collection config
        if output_dir := os.getenv("W8_RL_TRAJECTORIES_DIR"):
            config.collection.output_dir = output_dir

        # Logging
        if log_level := os.getenv("W8_RL_LOG_LEVEL"):
            config.log_level = log_level

        return config

    def to_dict(self) -> Dict:
        """Convert config to dictionary."""
        return {
            "llm": {
                "model": self.llm.model,
                "max_tokens": self.llm.max_tokens,
                "temperature": self.llm.temperature,
                "gcp_location": self.llm.gcp_location,
                # gcp_project auto-extracted from credentials, not serialized
            },
            "cdp": {
                "url": self.cdp.url,
                "max_retries": self.cdp.max_retries,
                "desktop_mode": self.cdp.desktop_mode,
                "viewport_width": self.cdp.viewport_width,
                "viewport_height": self.cdp.viewport_height,
            },
            "docker": {
                "network": self.docker.network,
                "image_prefix": self.docker.image_prefix,
                "android_container": self.docker.android_container,
            },
            "environment": {
                "max_steps": self.environment.max_steps,
                "timeout_seconds": self.environment.timeout_seconds,
                "wait_after_action": self.environment.wait_after_action,
                "capture_screenshots": self.environment.capture_screenshots,
            },
            "reward": {
                "test_weight": self.reward.test_weight,
                "visual_weight": self.reward.visual_weight,
                "mode": self.reward.mode,
                "success_threshold": self.reward.success_threshold,
            },
            "collection": {
                "output_dir": self.collection.output_dir,
                "save_screenshots": self.collection.save_screenshots,
                "save_intermediate": self.collection.save_intermediate,
            },
            "log_level": self.log_level,
        }

    def save(self, path: str):
        """Save configuration to YAML file."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from file or environment.

    Args:
        config_path: Optional path to YAML config file

    Returns:
        Config object
    """
    # Start with environment config
    config = Config.from_env()

    # Override with file config if provided
    if config_path and Path(config_path).exists():
        file_config = Config.from_yaml(config_path)
        # Merge (file takes precedence for non-None values)
        # For simplicity, just use file config for now
        config = file_config
        # Credentials path from env, project auto-extracted from JSON
        if config.llm.credentials_path is None:
            config.llm.credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
            # Trigger project extraction
            if config.llm.gcp_project is None:
                config.llm.gcp_project = config.llm._extract_project_from_credentials()

    return config
