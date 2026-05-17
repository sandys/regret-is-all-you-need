"""
Dataset and EnvGroupBuilder for Tinker RL integration.

Provides batch creation and GRPO group management for Design2Code tasks.
"""

import logging
import random
import re
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional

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
    1. Each adapter wraps its own EnvActor
    2. When cdp_pool_handle is provided, EnvActors share a CDPPool
       instead of creating individual CDPClients (fixes connection contention)
    3. When clip_server_handle is provided, EnvActors share a CLIPServer
       instead of loading CLIP model per actor (fixes 80s overhead per batch)
    4. Unique actor names include UUID to avoid collisions
    """

    def __init__(
        self,
        task_id: str,
        task_payload: dict[str, Any],
        renderer: W8RLRenderer,
        group_size: int = 4,
        max_tokens: int = 2048,
        cdp_pool_handle: Optional["ray.actor.ActorHandle"] = None,
        clip_server_handle: Optional["ray.actor.ActorHandle"] = None,
    ):
        """
        Initialize the builder.

        Args:
            task_id: Task identifier (e.g., "design2code_0000")
            task_payload: Task configuration dict
            renderer: Shared W8RLRenderer for token conversion
            group_size: Number of environments to create (GRPO K)
            max_tokens: Max tokens for action generation
            cdp_pool_handle: Optional shared CDPPool for BrowserContext isolation
            clip_server_handle: Optional shared CLIPServer for CLIP similarity
        """
        self.task_id = task_id
        self.task_payload = task_payload
        self.renderer = renderer
        self.group_size = group_size
        self.max_tokens = max_tokens
        self._cdp_pool_handle = cdp_pool_handle
        self._clip_server_handle = clip_server_handle

    def make_envs(self) -> list[TinkerEnvAdapter]:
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

        When cdp_pool_handle is provided:
        - EnvActor uses BrowserContext isolation via the pool
        - Much faster init (~2s vs 25-57s)
        - No connection contention between actors

        Returns:
            Ray actor handle for EnvActor
        """
        import ray
        from w8_rl.rollout.env_actor import EnvActor
        from w8_rl.rollout.griddly_actor import GriddlyEnvActor
        from w8_rl.rollout.config import RolloutConfig
        import os

        import ray

        from w8_rl.rollout.config import RolloutConfig
        from w8_rl.rollout.env_actor import EnvActor

        # Include UUID to avoid naming collisions in GRPO groups
        safe_task_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", self.task_id).strip("-")
        actor_name = f"tinker-env-{safe_task_id or 'task'}-{uuid.uuid4().hex[:8]}"

        # Create with config overrides from environment (Docker/runtime)
        config = RolloutConfig()
        config.cdp_url = os.environ.get("CDP_URL", config.cdp_url)
        config.adb_host = os.environ.get("ADB_HOST", config.adb_host)

        # Skip ADB reset if environment says so (for when ADB isn't available)
        skip_adb = os.environ.get("SKIP_ADB_RESET", "").lower() in ("1", "true", "yes")
        if skip_adb:
            config.skip_adb_reset = True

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

    def compute_group_rewards(self, trajectories: list[Trajectory]) -> list[float]:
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

    def logging_tags(self) -> list[str]:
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

    Supports shared resource mode via cdp_pool_handle and clip_server_handle:
    - CDPPool: Single WebSocket + BrowserContext isolation (fixes contention)
    - CLIPServer: Single CLIP model serving all actors (fixes 80s overhead)

    Supports difficulty-based filtering:
    - min_difficulty: Minimum fact count to include
    - max_difficulty: Maximum fact count to include
    - Uses rubric.json difficulty field (generated by generate_rubrics.py)

    Supports hard task biasing (WebGym research):
    - hard_task_bias: Fraction of hard tasks per batch (default 0.7)
    - hard_threshold: Difficulty threshold for "hard" classification (default 5)
    - weighted_sampling: Enable difficulty-weighted sampling (default True)
    """

    def __init__(
        self,
        tasks: list[dict[str, Any]],
        renderer: W8RLRenderer,
        group_size: int = 4,
        batch_size: int = 8,
        max_tokens: int = 2048,
        shuffle: bool = True,
        seed: int | None = None,
        cdp_pool_handle: Optional["ray.actor.ActorHandle"] = None,
        clip_server_handle: Optional["ray.actor.ActorHandle"] = None,
        min_difficulty: int | None = None,
        max_difficulty: int | None = None,
        hard_task_bias: float = 0.7,
        hard_threshold: int = 5,
        weighted_sampling: bool = True,
    ):
        """
        Initialize the dataset.

        Args:
            tasks: List of task payloads (dicts with instance_id, etc.)
            renderer: Shared W8RLRenderer for token conversion
            group_size: GRPO K (environments per task)
            batch_size: Tasks per batch
            max_tokens: Max tokens for action generation
            shuffle: Whether to shuffle tasks (recommended: True for uniform sampling)
            seed: Random seed for shuffling
            cdp_pool_handle: Optional shared CDPPool for BrowserContext isolation
            clip_server_handle: Optional shared CLIPServer for CLIP similarity
            min_difficulty: Minimum difficulty (fact count) to include
            max_difficulty: Maximum difficulty (fact count) to include
            hard_task_bias: Fraction of hard tasks per batch (0.0-1.0, default 0.7)
                           Based on WebGym research showing 70% hard, 30% easy outperforms uniform
            hard_threshold: Difficulty threshold for "hard" classification (default 5)
            weighted_sampling: Enable difficulty-weighted sampling (default True)
        """
        self.tasks = list(tasks)  # Copy to avoid modifying original
        self.renderer = renderer
        self.group_size = group_size
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self._cdp_pool_handle = cdp_pool_handle
        self._clip_server_handle = clip_server_handle
        self.hard_task_bias = hard_task_bias
        self.hard_threshold = hard_threshold
        self.weighted_sampling = weighted_sampling
        self._seed = seed
        self._rng = random.Random(seed)

        # Filter by difficulty if specified
        original_count = len(self.tasks)
        if min_difficulty is not None or max_difficulty is not None:
            self.tasks = self._filter_by_difficulty(
                self.tasks, min_difficulty, max_difficulty
            )
            logger.info(
                f"W8RLRLDataset: Filtered {original_count} -> {len(self.tasks)} tasks "
                f"(difficulty {min_difficulty or 0}-{max_difficulty or 'inf'})"
            )

        # Split tasks into easy and hard buckets for weighted sampling
        self._easy_tasks: list[dict[str, Any]] = []
        self._hard_tasks: list[dict[str, Any]] = []
        for task in self.tasks:
            difficulty = task.get("difficulty", 0)
            if difficulty >= hard_threshold:
                self._hard_tasks.append(task)
            else:
                self._easy_tasks.append(task)

        # Shuffle buckets
        if shuffle:
            self._rng.shuffle(self._easy_tasks)
            self._rng.shuffle(self._hard_tasks)
            self._rng.shuffle(self.tasks)

        pool_mode = "enabled" if cdp_pool_handle else "disabled"
        clip_mode = "enabled" if clip_server_handle else "disabled"
        sampling_mode = f"weighted ({hard_task_bias:.0%} hard)" if weighted_sampling else "uniform"
        logger.info(
            f"W8RLRLDataset: {len(self.tasks)} tasks "
            f"({len(self._easy_tasks)} easy, {len(self._hard_tasks)} hard), "
            f"batch_size={batch_size}, group_size={group_size}, "
            f"sampling={sampling_mode}, "
            f"cdp_pool={pool_mode}, clip_server={clip_mode}"
        )

    @staticmethod
    def _filter_by_difficulty(
        tasks: list[dict[str, Any]],
        min_difficulty: int | None,
        max_difficulty: int | None,
    ) -> list[dict[str, Any]]:
        """
        Filter tasks by difficulty (fact count from rubric).

        Tasks without difficulty field are included (difficulty=0).

        Args:
            tasks: List of task payloads
            min_difficulty: Minimum difficulty to include (inclusive)
            max_difficulty: Maximum difficulty to include (inclusive)

        Returns:
            Filtered list of tasks
        """
        filtered = []
        for task in tasks:
            difficulty = task.get("difficulty", 0)
            if min_difficulty is not None and difficulty < min_difficulty:
                continue
            if max_difficulty is not None and difficulty > max_difficulty:
                continue
            filtered.append(task)
        return filtered

    def get_batch(self, i_batch: int) -> list[W8RLEnvGroupBuilder]:
        """
        Get batch of EnvGroupBuilders for iteration i_batch.

        When weighted_sampling is enabled, uses hard task biasing:
        - 70% of batch comes from hard tasks (difficulty >= hard_threshold)
        - 30% of batch comes from easy tasks (difficulty < hard_threshold)

        Based on WebGym research showing hard task biasing outperforms uniform sampling.

        Args:
            i_batch: Batch index (wraps around if needed)

        Returns:
            List of EnvGroupBuilders (one per task in batch)
        """
        if not self.tasks:
            return []

        if self.weighted_sampling and self._hard_tasks and self._easy_tasks:
            # Weighted sampling: favor hard tasks
            batch_tasks = self._get_batch_weighted(i_batch)
        else:
            # Uniform sampling (original behavior)
            batch_tasks = self._get_batch_uniform(i_batch)

        builders = []
        for task in batch_tasks:
            task_id = task.get("instance_id", task.get("task_id", "unknown"))
            builder = W8RLEnvGroupBuilder(
                task_id=task_id,
                task_payload=task,
                renderer=self.renderer,
                group_size=self.group_size,
                max_tokens=self.max_tokens,
                cdp_pool_handle=self._cdp_pool_handle,
                clip_server_handle=self._clip_server_handle,
            )
            builders.append(builder)

        # Log difficulty distribution for monitoring
        difficulties = [t.get("difficulty", 0) for t in batch_tasks]
        n_hard = sum(1 for d in difficulties if d >= self.hard_threshold)
        logger.debug(
            f"W8RLRLDataset: batch {i_batch}, {len(builders)} tasks "
            f"({n_hard} hard, {len(builders) - n_hard} easy)"
        )
        return builders

    def _get_batch_uniform(self, i_batch: int) -> list[dict[str, Any]]:
        """Get batch using uniform sampling (original behavior)."""
        # Compute batch indices with wraparound
        start = (i_batch * self.batch_size) % len(self.tasks)
        end = start + self.batch_size

        # Handle wraparound
        if end <= len(self.tasks):
            return self.tasks[start:end]
        else:
            # Wrap around to beginning
            return self.tasks[start:] + self.tasks[: end - len(self.tasks)]

    def _get_batch_weighted(self, i_batch: int) -> list[dict[str, Any]]:
        """
        Get batch using hard task biasing (WebGym research).

        Samples hard_task_bias fraction from hard tasks, rest from easy tasks.
        Falls back to available tasks if one bucket is exhausted.
        """
        batch_tasks = []

        for _ in range(self.batch_size):
            # Decide whether to sample hard or easy
            if self._rng.random() < self.hard_task_bias:
                # Sample from hard tasks
                if self._hard_tasks:
                    task = self._rng.choice(self._hard_tasks)
                elif self._easy_tasks:
                    task = self._rng.choice(self._easy_tasks)
                else:
                    continue
            else:
                # Sample from easy tasks
                if self._easy_tasks:
                    task = self._rng.choice(self._easy_tasks)
                elif self._hard_tasks:
                    task = self._rng.choice(self._hard_tasks)
                else:
                    continue
            batch_tasks.append(task)

        return batch_tasks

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
    limit: int | None = None,
) -> list[dict[str, Any]]:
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

        # Load rubric for difficulty and max_steps if present
        rubric_path = subdir / "rubric.json"
        rubric = {}
        if rubric_path.exists():
            try:
                with open(rubric_path) as f:
                    rubric = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load rubric from {rubric_path}: {e}")

        # Determine difficulty and max_steps
        # Priority: metadata > rubric > defaults
        difficulty = metadata.get("difficulty", rubric.get("difficulty", 0))
        max_steps = metadata.get("max_steps", rubric.get("max_steps", 1))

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
            "difficulty": difficulty,
            "max_steps": max_steps,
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
        
def load_swebench_tasks(
    task_dir: str,
    limit: int | None = None,
    min_difficulty: int | None = None,
    max_difficulty: int | None = None,
) -> list[dict[str, Any]]:
    """
    Load SWE-bench tasks from a directory.

    Expected structure (created by prepare_swebench_tasks.py):
    task_dir/
    ├── django__django-10554/
    │   ├── metadata.json
    │   └── rubric.json
    ├── django__django-10880/
    │   └── ...
    └── ...

    Args:
        task_dir: Path to tasks directory
        limit: Max number of tasks to load (None = all)
        min_difficulty: Minimum difficulty (fact count) to include
        max_difficulty: Maximum difficulty (fact count) to include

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
    seen_ids: set[str] = set()
    for yaml_path in sorted(task_path.rglob("griddly.yaml")):
        subdir = yaml_path.parent
        if not subdir.is_dir():
            continue

        relative_id = subdir.relative_to(task_path).as_posix()

        # 1. Load metadata.json
        metadata_path = subdir / "metadata.json"
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)

        instance_id = metadata.get("instance_id") or relative_id
        if instance_id in seen_ids:
            logger.warning(f"Duplicate Griddly task id {instance_id}; skipping {subdir}")
            continue
        seen_ids.add(instance_id)
        
        # 2. Parse griddly.yaml (The Rulebook)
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
            "difficulty": metadata.get("difficulty", 0),
            "max_steps": metadata.get("max_steps", 100),
            "game_url": metadata.get("game_url", "wootzapp://wootz-griddly"),
        }
        tasks.append(task)
        
        if limit is not None and len(tasks) >= limit:
            break
            
    logger.info(f"Loaded {len(tasks)} enriched Griddly tasks from {task_dir}")
    return tasks
