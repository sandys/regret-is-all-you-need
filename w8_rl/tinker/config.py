"""
Configuration for Tinker RL integration.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TinkerConfig:
    """
    Configuration for Tinker RL training.

    Controls model, tokenization, and training parameters.
    """

    # Model configuration
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    max_tokens: int = 2048  # Max tokens for action generation

    # Stop sequences for action generation
    stop_sequences: List[str] = field(default_factory=lambda: ["</action>"])
    include_stop_sequence: bool = True

    # GRPO configuration
    group_size: int = 4  # Number of rollouts per task for GRPO
    batch_size: int = 8  # Number of tasks per batch

    # Ray configuration
    ray_address: Optional[str] = None  # e.g., "ray://griddly-ray-head:10001"
    ray_timeout_s: float = 300.0  # Timeout for Ray calls (5 minutes)

    # Environment configuration
    env_timeout_s: float = 120.0  # Timeout for env operations (2 minutes)
    max_steps: int = 1  # Design2Code is single-step

    # Output configuration
    output_dir: str = "output"
    save_trajectories: bool = True

    # Debug options
    dry_run: bool = False  # If True, don't call Tinker API
    verbose: bool = False

    def __post_init__(self) -> None:
        """Validate configuration."""
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {self.max_tokens}")
        if self.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.group_size}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")


@dataclass
class DesignToCodeConfig(TinkerConfig):
    """
    Configuration specific to Design2Code tasks.

    Extends TinkerConfig with Design2Code-specific settings.
    """

    # Design2Code is single-step (generate HTML from reference image)
    max_steps: int = 1

    # HTML generation typically needs more tokens
    max_tokens: int = 4096

    # System prompt for Design2Code
    system_prompt: str = """You are an expert web developer. Your task is to generate HTML/CSS that
visually matches the reference image as closely as possible.

Output your HTML code wrapped in action tags:
<action>{"type":"submit","content":"<html>...</html>"}</action>

Requirements:
- Generate complete, valid HTML with inline CSS
- Match the visual layout, colors, fonts, and spacing of the reference
- Use semantic HTML elements where appropriate
- Ensure the page is responsive and renders correctly"""

    # Whether to include reference image in prompt
    include_reference_image: bool = True
