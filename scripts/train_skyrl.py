#!/usr/bin/env python3
"""
SkyRL Training Script for SWE-bench Visual Tasks.

Launches GRPO training with our multi-signal rewards (visual, semantic,
ChromiumRL, patch similarity).

Usage:
    # From ray-head container
    python scripts/train_skyrl.py --config configs/skyrl/grpo_swebench.yaml

    # With custom options
    python scripts/train_skyrl.py --config configs/skyrl/grpo_swebench.yaml \
        --epochs 3 \
        --wandb-project my-project
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Expand environment variables in string values
    config = expand_env_vars(config)

    return config


def expand_env_vars(obj):
    """Recursively expand environment variables in config."""
    if isinstance(obj, str):
        # Handle ${VAR:-default} pattern
        import re
        pattern = r'\$\{([^}:]+)(?::-([^}]*))?\}'
        def replace(match):
            var_name = match.group(1)
            default = match.group(2) or ""
            return os.environ.get(var_name, default)
        return re.sub(pattern, replace, obj)
    elif isinstance(obj, dict):
        return {k: expand_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [expand_env_vars(item) for item in obj]
    return obj


def validate_environment():
    """Validate training environment is properly set up."""
    issues = []

    # Check Ray
    try:
        import ray
        if not ray.is_initialized():
            ray.init(address="auto", ignore_reinit_error=True)
        logger.info(f"Ray cluster: {ray.cluster_resources()}")
    except Exception as e:
        issues.append(f"Ray not available: {e}")

    # Check SkyRL
    try:
        import skyrl_train
        import skyrl_gym
        logger.info("SkyRL packages available")
    except ImportError as e:
        issues.append(f"SkyRL not installed: {e}")

    # Check data files
    data_dir = Path("data/swebench")
    if not (data_dir / "train.parquet").exists():
        issues.append(
            f"Training data not found at {data_dir / 'train.parquet'}. "
            "Run: python -m w8_rl.skyrl.data.parquet_converter -o data/swebench"
        )

    # Check Docker
    try:
        import docker
        client = docker.from_env()
        client.ping()
        logger.info("Docker connection OK")
    except Exception as e:
        issues.append(f"Docker not available: {e}")

    if issues:
        logger.error("Environment validation failed:")
        for issue in issues:
            logger.error(f"  - {issue}")
        return False

    logger.info("Environment validation passed")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Train W8-RL with SkyRL"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/skyrl/grpo_swebench.yaml",
        help="Path to training config",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override number of epochs",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        help="Override W&B project name",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and environment without training",
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Path to checkpoint to resume from",
    )

    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Apply overrides
    if args.epochs:
        config["trainer"]["epochs"] = args.epochs
    if args.wandb_project:
        config["logging"]["wandb"]["project"] = args.wandb_project

    # Validate environment
    if not validate_environment():
        sys.exit(1)

    if args.dry_run:
        logger.info("Dry run complete - config and environment OK")
        logger.info(f"Config: {yaml.dump(config, default_flow_style=False)}")
        return

    # Import training modules
    logger.info("Importing SkyRL training modules...")

    try:
        # Note: These imports will fail until SkyRL is properly installed
        # This is a placeholder for the actual SkyRL training integration
        from w8_rl.skyrl.env import SWEBenchSkyRLEnv
        from w8_rl.skyrl.generator import SWEBenchGenerator
        from w8_rl.skyrl.reward import RewardWeights

        logger.info("W8-RL SkyRL modules loaded")

        # Initialize generator with config
        generator_config = config.get("generator", {})
        generator = SWEBenchGenerator(
            max_turns=generator_config.get("max_turns", 30),
            cdp_url=generator_config.get("cdp_url", "http://localhost:9224"),
            docker_network=generator_config.get("docker_network", "ray-w8-rl"),
            android_container_name=generator_config.get("android_container", "android-sidecar-0"),
            reward_weights=generator_config.get("reward_weights"),
            restart_emulator=generator_config.get("restart_emulator", True),
            emulator_warmup_seconds=generator_config.get("emulator_warmup_seconds", 60),
        )

        logger.info("Generator initialized")

        # TODO: Integrate with actual SkyRL trainer
        # This requires skyrl-train to be properly installed and configured
        #
        # from skyrl_train import Trainer
        # trainer = Trainer(config)
        # trainer.train()

        logger.warning(
            "Full SkyRL training integration pending. "
            "Generator and environment are ready for use."
        )

        # For now, just demonstrate the environment works
        logger.info("Testing environment with sample task...")

        # Load a sample task
        import pyarrow.parquet as pq
        train_data = pq.read_table("data/swebench/train.parquet")

        if len(train_data) > 0:
            sample = train_data.to_pylist()[0]
            logger.info(f"Sample task: {sample['instance_id']}")

            # Test environment initialization
            env = SWEBenchSkyRLEnv(
                instance_id=sample["instance_id"],
                cdp_url=generator_config.get("cdp_url", "http://localhost:9224"),
                max_turns=5,  # Quick test
            )

            try:
                # ConversationType input per SkyRL spec
                problem_statement = sample.get("problem_statement", "")
                prompt_conv = [{"role": "user", "content": problem_statement}]
                initial_conv, meta = env.init(prompt_conv)
                prompt = initial_conv[0]["content"] if initial_conv else ""
                logger.info(f"Environment initialized. Prompt length: {len(prompt)}")
                logger.info(f"Metadata: {meta}")
            finally:
                env.close()

            logger.info("Environment test complete!")

    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error(
            "Make sure SkyRL is installed: "
            "pip install git+https://github.com/NovaSky-AI/SkyRL.git#subdirectory=skyrl-train"
        )
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
