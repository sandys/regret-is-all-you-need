"""
Dataset and EnvGroupBuilder for Tinker RL integration.

Provides batch creation and GRPO group management for Design2Code tasks.
"""

import logging
import random
import uuid
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from w8_rl.tinker.env_adapter import TinkerEnvAdapter
from w8_rl.tinker.renderer import W8RLRenderer
from w8_rl.tinker.types import Trajectory

if TYPE_CHECKING:
    import ray

logger = logging.getLogger(__name__)


class W8RLEnvGroupBuilder:
    """
    Creates group of TinkerEnvAdapter instances for same task.

    For GRPO training, multiple rollouts are needed per task to compute
    relative advantages. This builder creates N independent environments
    for the same task.

    Key design decisions:
    1. Each adapter wraps its own EnvActor (no pooling)
    2. EnvActors are created fresh per env (not reused)
    3. Unique actor names include UUID to avoid collisions
    4. This differs from SkyRL which reuses EnvActors via reset_external()
    """

    def __init__(
        self,
        task_id: str,
        task_payload: Dict[str, Any],
        renderer: W8RLRenderer,
        group_size: int = 4,
        max_tokens: int = 2048,
    ):
        """
        Initialize the builder.

        Args:
            task_id: Task identifier (e.g., "design2code_0000")
            task_payload: Task configuration dict
            renderer: Shared W8RLRenderer for token conversion
            group_size: Number of environments to create (GRPO K)
            max_tokens: Max tokens for action generation
        """
        self.task_id = task_id
        self.task_payload = task_payload
        self.renderer = renderer
        self.group_size = group_size
        self.max_tokens = max_tokens

    def make_envs(self) -> List[TinkerEnvAdapter]:
        """
        Create group_size independent environments for same task.

        Each env gets a FRESH EnvActor (no pooling/reuse).

        Returns:
            List of TinkerEnvAdapter instances
        """
        envs = []
        for i in range(self.group_size):
            env_actor = self._create_env_actor()
            adapter = TinkerEnvAdapter(
                task_id=self.task_id,
                task_payload=self.task_payload,
                renderer=self.renderer,
                env_actor=env_actor,
                max_tokens=self.max_tokens,
            )
            envs.append(adapter)
            logger.debug(
                f"W8RLEnvGroupBuilder: created env {i+1}/{self.group_size} "
                f"for task {self.task_id}"
            )
        return envs

    def _create_env_actor(self) -> "ray.actor.ActorHandle":
        """
        Create new EnvActor (Ray actor wrapper).

        IMPORTANT: Must use EnvActor (Ray actor), NOT EnvActorBase.
        EnvActorBase is not a Ray actor and will crash if .remote() is called.

        Returns:
            Ray actor handle for EnvActor
        """
        import ray
        from w8_rl.rollout.env_actor import EnvActor
        from w8_rl.rollout.griddly_actor import GriddlyEnvActor
        from w8_rl.rollout.config import RolloutConfig
        import os

        # Include UUID to avoid naming collisions in GRPO groups
        actor_name = f"tinker-env-{self.task_id}-{uuid.uuid4().hex[:8]}"

        # Create with config overrides from environment (Docker/runtime)
        config = RolloutConfig()
        config.cdp_url = os.environ.get("CDP_URL", config.cdp_url)
        config.adb_host = os.environ.get("ADB_HOST", config.adb_host)

        # Unique env_id to avoid collisions in screenshots/metrics
        env_id = uuid.uuid4().int & 0x7FFFFFFF

        task_type = self.task_payload.get("task_type", "design2code")
        if task_type == "griddly":
            logger.info(f"Creating GriddlyEnvActor for task {self.task_id}")
            actor = GriddlyEnvActor.options(name=actor_name).remote(
                env_id=env_id,
                config=config,
            )
        else:
            actor = EnvActor.options(name=actor_name).remote(
                env_id=env_id,
                config=config,
            )
        # CRITICAL: Boot the actor before returning
        # Without boot(), CDP connection is never established and all operations fail
        ray.get(actor.boot.remote())
        return actor

    def compute_group_rewards(self, trajectories: List[Trajectory]) -> List[float]:
        """
        Compute final rewards for GRPO ranking.

        For GRPO, we need relative rewards within the group to compute
        advantages. This method extracts total rewards from trajectories.

        Args:
            trajectories: List of trajectories from group rollouts

        Returns:
            List of total rewards (one per trajectory)
        """
        rewards = []
        for traj in trajectories:
            total = sum(t.reward for t in traj.transitions)
            rewards.append(total)
        return rewards

    def logging_tags(self) -> List[str]:
        """
        Get logging tags for this group.

        Returns:
            List of tags for Tinker logging
        """
        return [self.task_id]


class W8RLRLDataset:
    """
    Dataset of Design2Code tasks for Tinker RL training.

    Yields batches of EnvGroupBuilders for training iterations.
    Each batch contains multiple tasks, each with multiple rollouts (GRPO).
    """

    def __init__(
        self,
        tasks: List[Dict[str, Any]],
        renderer: W8RLRenderer,
        group_size: int = 4,
        batch_size: int = 8,
        max_tokens: int = 2048,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        """
        Initialize the dataset.

        Args:
            tasks: List of task payloads (dicts with instance_id, etc.)
            renderer: Shared W8RLRenderer for token conversion
            group_size: GRPO K (environments per task)
            batch_size: Tasks per batch
            max_tokens: Max tokens for action generation
            shuffle: Whether to shuffle tasks
            seed: Random seed for shuffling
        """
        self.tasks = list(tasks)  # Copy to avoid modifying original
        self.renderer = renderer
        self.group_size = group_size
        self.batch_size = batch_size
        self.max_tokens = max_tokens

        if shuffle:
            if seed is not None:
                random.seed(seed)
            random.shuffle(self.tasks)

        logger.info(
            f"W8RLRLDataset: {len(self.tasks)} tasks, "
            f"batch_size={batch_size}, group_size={group_size}"
        )

    def get_batch(self, i_batch: int) -> List[W8RLEnvGroupBuilder]:
        """
        Get batch of EnvGroupBuilders for iteration i_batch.

        Args:
            i_batch: Batch index (wraps around if needed)

        Returns:
            List of EnvGroupBuilders (one per task in batch)
        """
        if not self.tasks:
            return []

        # Compute batch indices with wraparound
        start = (i_batch * self.batch_size) % len(self.tasks)
        end = start + self.batch_size

        # Handle wraparound
        if end <= len(self.tasks):
            batch_tasks = self.tasks[start:end]
        else:
            # Wrap around to beginning
            batch_tasks = self.tasks[start:] + self.tasks[: end - len(self.tasks)]

        builders = []
        for task in batch_tasks:
            task_id = task.get("instance_id", task.get("task_id", "unknown"))
            builder = W8RLEnvGroupBuilder(
                task_id=task_id,
                task_payload=task,
                renderer=self.renderer,
                group_size=self.group_size,
                max_tokens=self.max_tokens,
            )
            builders.append(builder)

        logger.debug(
            f"W8RLRLDataset: batch {i_batch}, {len(builders)} tasks"
        )
        return builders

    def __len__(self) -> int:
        """Get number of batches in dataset."""
        if not self.tasks:
            return 0
        return (len(self.tasks) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """Iterate over batches."""
        for i in range(len(self)):
            yield self.get_batch(i)


def load_design2code_tasks(
    task_dir: str,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load Design2Code tasks from a directory.

    Expected structure:
    task_dir/
    ├── design2code_0000/
    │   ├── reference.png
    │   ├── reference.html
    │   └── metadata.json
    ├── design2code_0001/
    │   └── ...
    └── ...

    Args:
        task_dir: Path to tasks directory
        limit: Max number of tasks to load (None = all)

    Returns:
        List of task payload dicts
    """
    import json
    from pathlib import Path

    task_path = Path(task_dir)
    if not task_path.exists():
        raise FileNotFoundError(f"Task directory not found: {task_dir}")

    tasks = []
    for subdir in sorted(task_path.iterdir()):
        if not subdir.is_dir():
            continue

        instance_id = subdir.name

        # Look for reference image
        reference_image = None
        for img_name in ["reference.png", "reference.jpg", "reference.webp"]:
            img_path = subdir / img_name
            if img_path.exists():
                reference_image = str(img_path)
                break

        if reference_image is None:
            logger.warning(f"No reference image found in {subdir}, skipping")
            continue

        # Load metadata if present
        metadata_path = subdir / "metadata.json"
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)

        # Build task payload
        task = {
            "task_type": "design2code",
            "instance_id": instance_id,
            "task_id": instance_id,
            "problem_statement": metadata.get(
                "problem_statement",
                "Generate HTML/CSS that visually matches the reference image.",
            ),
            "reference_image": reference_image,
            "reference_html": str(subdir / "reference.html")
            if (subdir / "reference.html").exists()
            else "",
            "task_dir": str(subdir),
            "max_steps": 1,  # Design2Code is single-step
        }
        tasks.append(task)

        if limit is not None and len(tasks) >= limit:
            break

    logger.info(f"Loaded {len(tasks)} Design2Code tasks from {task_dir}")
    return tasks


def load_griddly_tasks(
    task_dir: str,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load Griddly tasks from a directory and parse their rules from griddly.yaml.
    
    Expected structure:
    task_dir/
    ├── griddly_game_0001/
    │   ├── griddly.yaml
    │   └── metadata.json
    
    Args:
        task_dir: Path to tasks directory
        limit: Max number of tasks to load
        
    Returns:
        List of task payloads with parsed rules.
    """
    import json
    import yaml
    from pathlib import Path
    
    task_path = Path(task_dir)
    if not task_path.exists():
        raise FileNotFoundError(f"Task directory not found: {task_dir}")
        
    tasks = []
    for subdir in sorted(task_path.iterdir()):
        if not subdir.is_dir():
            continue
            
        instance_id = subdir.name
        
        # Check if it's a griddly task
        if not instance_id.startswith("griddly_"):
            continue
            
        # 1. Load metadata.json
        metadata_path = subdir / "metadata.json"
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
        
        # 2. Parse griddly.yaml (The Rulebook)
        yaml_path = subdir / "griddly.yaml"
        game_name = "Griddly Game"
        game_description = "Navigate the maze to reach the goal."
        legend = {}
        action_space = {}
        win_condition = "Reach the goal."
        
        if yaml_path.exists():
            try:
                with open(yaml_path) as f:
                    game_config = yaml.safe_load(f)
                
                env_cfg = game_config.get("Environment", {})
                game_name = env_cfg.get("Name", game_name)
                game_description = env_cfg.get("Description", game_description)
                
                # Extract Legend (Symbols)
                for obj in game_config.get("Objects", []):
                    char = obj.get("MapCharacter")
                    name = obj.get("Name")
                    if char and name:
                        legend[char] = name
                
                # Extract Action Space (Controls)
                for act in game_config.get("Actions", []):
                    act_name = act.get("Name")
                    if not act_name: continue
                    
                    # Ignore internal actions (e.g. enemy movement)
                    if act.get("InputMapping", {}).get("Internal"): continue
                    
                    inputs = {}
                    input_map = act.get("InputMapping", {}).get("Inputs", {})
                    for inp_id, inp_data in input_map.items():
                        inputs[str(inp_id)] = inp_data.get("Description", f"Action {inp_id}")
                    
                    # Default for cardinal movement if not specified
                    if not inputs and act_name == "move":
                        inputs = {"WASD": "Cardinal Movement (Up, Down, Left, Right)"}
                        
                    action_space[act_name] = {"inputs": inputs}
                
                # Extract Win Condition
                win_cfg = env_cfg.get("Termination", {}).get("Win")
                if win_cfg:
                    win_condition = str(win_cfg)
                    
            except Exception as e:
                logger.warning(f"Failed to parse griddly.yaml for {instance_id}: {e}")

        # 3. Build Unified Payload
        task = {
            "task_type": "griddly",
            "instance_id": instance_id,
            "task_id": instance_id,
            "problem_statement": game_description,
            "game_name": game_name,
            "game_description": game_description,
            "legend": legend,
            "action_space": action_space,
            "win_condition": win_condition,
            "task_dir": str(subdir),
            "max_steps": metadata.get("max_steps", 100),
            "game_url": metadata.get("game_url", "wootzapp://wootz-griddly"),
        }
        tasks.append(task)
        
        if limit is not None and len(tasks) >= limit:
            break
            
    logger.info(f"Loaded {len(tasks)} enriched Griddly tasks from {task_dir}")
    return tasks
