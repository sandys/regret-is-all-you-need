"""
Curriculum learning strategies for Griddly RL training.

Supports different training modes:
1. Single game, level-by-level progression
2. Multi-game, level-specific training
3. Full curriculum (all levels × all games)
"""

import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Iterator
from enum import Enum

logger = logging.getLogger(__name__)


class CurriculumMode(Enum):
    """Training curriculum modes."""
    SINGLE_GAME_PROGRESSIVE = "single_progressive"  # One game, level by level
    MULTI_GAME_LEVEL_LOCKED = "multi_level_locked"  # Multiple games, same level
    FULL_CURRICULUM = "full"  # All games, all levels
    RANDOM = "random"  # Random sampling


@dataclass
class TrainingStage:
    """A single training stage in the curriculum."""
    stage_id: int
    task_ids: List[str]  # Which games to train on
    level: Optional[int]  # Which level (None = all levels)
    iterations: int  # How many training iterations
    learning_rate: float
    group_size: int
    max_steps: int
    
    def __repr__(self):
        tasks_str = ", ".join(self.task_ids[:3]) + ("..." if len(self.task_ids) > 3 else "")
        level_str = f"L{self.level}" if self.level is not None else "all_levels"
        return f"Stage{self.stage_id}[{tasks_str}|{level_str}|{self.iterations}iter]"


@dataclass
class HyperparamSchedule:
    """Hyperparameter adaptation schedule."""
    initial_lr: float = 4e-5
    lr_decay: float = 0.95  # Multiply LR by this after each stage
    min_lr: float = 1e-6
    
    initial_group_size: int = 2
    max_group_size: int = 8
    group_size_increase: int = 0  # Add this many games per stage
    
    initial_max_steps: int = 20
    max_steps_increase: int = 10  # Add this many steps per stage
    final_max_steps: int = 100


class CurriculumScheduler:
    """
    Manages curriculum learning schedules.
    
    Generates training stages based on mode and hyperparameter schedules.
    """
    
    def __init__(
        self,
        tasks: List[Dict[str, Any]],
        mode: CurriculumMode = CurriculumMode.SINGLE_GAME_PROGRESSIVE,
        iterations_per_stage: int = 5,
        hyperparam_schedule: Optional[HyperparamSchedule] = None,
        max_levels: int = 5,
    ):
        """
        Initialize curriculum scheduler.
        
        Args:
            tasks: List of task metadata dicts
            mode: Curriculum mode
            iterations_per_stage: Training iterations per stage
            hyperparam_schedule: Hyperparameter adaptation schedule
            max_levels: Maximum number of levels per game
        """
        self.tasks = tasks
        self.mode = mode
        self.iterations_per_stage = iterations_per_stage
        self.hyperparam_schedule = hyperparam_schedule or HyperparamSchedule()
        self.max_levels = max_levels
        self.stages: List[TrainingStage] = []
        self._build_curriculum()
    
    def _build_curriculum(self):
        """Build curriculum stages based on mode."""
        if self.mode == CurriculumMode.SINGLE_GAME_PROGRESSIVE:
            self._build_single_game_progressive()
        elif self.mode == CurriculumMode.MULTI_GAME_LEVEL_LOCKED:
            self._build_multi_game_level_locked()
        elif self.mode == CurriculumMode.FULL_CURRICULUM:
            self._build_full_curriculum()
        elif self.mode == CurriculumMode.RANDOM:
            self._build_random_curriculum()
        
        logger.info(f"Built curriculum with {len(self.stages)} stages ({self.mode.value})")
        for stage in self.stages:
            logger.info(f"  {stage}")
    
    def _build_single_game_progressive(self):
        """
        Mode 1: Single game, level-by-level.
        
        Example: griddly_labyrinth
          Stage 1: Level 1, 5 iterations, lr=4e-5
          Stage 2: Level 2, 5 iterations, lr=3.8e-5
          Stage 3: Level 3, 5 iterations, lr=3.6e-5
          ...
        """
        if not self.tasks:
            return
        
        # Use first task only
        task = self.tasks[0]
        task_id = task.get("instance_id", task.get("task_id"))
        
        for level in range(self.max_levels):
            stage_id = level
            lr = self._get_lr_for_stage(stage_id)
            group_size = self._get_group_size_for_stage(stage_id)
            max_steps = self._get_max_steps_for_stage(stage_id)
            
            stage = TrainingStage(
                stage_id=stage_id,
                task_ids=[task_id],
                level=level,
                iterations=self.iterations_per_stage,
                learning_rate=lr,
                group_size=group_size,
                max_steps=max_steps,
            )
            self.stages.append(stage)
    
    def _build_multi_game_level_locked(self):
        """
        Mode 2: Multiple games, level-locked.
        
        Example: Train on level 0 of all games
          Stage 1: [labyrinth, zelda, sokoban], Level 0, 5 iterations
          Stage 2: [labyrinth, zelda, sokoban], Level 1, 5 iterations
          ...
        """
        task_ids = [t.get("instance_id", t.get("task_id")) for t in self.tasks]
        
        for level in range(self.max_levels):
            stage_id = level
            lr = self._get_lr_for_stage(stage_id)
            group_size = self._get_group_size_for_stage(stage_id)
            max_steps = self._get_max_steps_for_stage(stage_id)
            
            stage = TrainingStage(
                stage_id=stage_id,
                task_ids=task_ids,
                level=level,
                iterations=self.iterations_per_stage,
                learning_rate=lr,
                group_size=group_size,
                max_steps=max_steps,
            )
            self.stages.append(stage)
    
    def _build_full_curriculum(self):
        """
        Mode 3: Full curriculum (all games × all levels).
        
        Example:
          Stage 1: All games, Level 0, 5 iterations
          Stage 2: All games, Level 1, 5 iterations
          Stage 3: All games, Level 2, 5 iterations
          ...
          Stage N: All games, all levels, 10 iterations (final mixed)
        """
        task_ids = [t.get("instance_id", t.get("task_id")) for t in self.tasks]
        
        # Level-by-level progression
        for level in range(self.max_levels):
            stage_id = level
            lr = self._get_lr_for_stage(stage_id)
            group_size = self._get_group_size_for_stage(stage_id)
            max_steps = self._get_max_steps_for_stage(stage_id)
            
            stage = TrainingStage(
                stage_id=stage_id,
                task_ids=task_ids,
                level=level,
                iterations=self.iterations_per_stage,
                learning_rate=lr,
                group_size=group_size,
                max_steps=max_steps,
            )
            self.stages.append(stage)
        
        # Final mixed stage (all levels)
        final_stage_id = self.max_levels
        stage = TrainingStage(
            stage_id=final_stage_id,
            task_ids=task_ids,
            level=None,  # All levels
            iterations=self.iterations_per_stage * 2,  # Longer final stage
            learning_rate=self._get_lr_for_stage(final_stage_id),
            group_size=self._get_group_size_for_stage(final_stage_id),
            max_steps=self._get_max_steps_for_stage(final_stage_id),
        )
        self.stages.append(stage)
    
    def _build_random_curriculum(self):
        """
        Mode 4: Random sampling (baseline).
        
        Single stage with all games, all levels.
        """
        task_ids = [t.get("instance_id", t.get("task_id")) for t in self.tasks]
        
        stage = TrainingStage(
            stage_id=0,
            task_ids=task_ids,
            level=None,
            iterations=self.iterations_per_stage * self.max_levels,
            learning_rate=self.hyperparam_schedule.initial_lr,
            group_size=self.hyperparam_schedule.initial_group_size,
            max_steps=self.hyperparam_schedule.initial_max_steps,
        )
        self.stages.append(stage)
    
    def _get_lr_for_stage(self, stage_id: int) -> float:
        """Get learning rate for stage with decay."""
        lr = self.hyperparam_schedule.initial_lr * (
            self.hyperparam_schedule.lr_decay ** stage_id
        )
        return max(lr, self.hyperparam_schedule.min_lr)
    
    def _get_group_size_for_stage(self, stage_id: int) -> int:
        """Get group size for stage (can increase difficulty)."""
        group_size = (
            self.hyperparam_schedule.initial_group_size
            + stage_id * self.hyperparam_schedule.group_size_increase
        )
        return min(group_size, self.hyperparam_schedule.max_group_size)
    
    def _get_max_steps_for_stage(self, stage_id: int) -> int:
        """Get max steps for stage (can increase episode length)."""
        max_steps = (
            self.hyperparam_schedule.initial_max_steps
            + stage_id * self.hyperparam_schedule.max_steps_increase
        )
        return min(max_steps, self.hyperparam_schedule.final_max_steps)
    
    def iter_stages(self) -> Iterator[TrainingStage]:
        """Iterate through curriculum stages."""
        for stage in self.stages:
            yield stage
    
    def get_stage(self, stage_id: int) -> Optional[TrainingStage]:
        """Get specific stage by ID."""
        for stage in self.stages:
            if stage.stage_id == stage_id:
                return stage
        return None
    
    def total_iterations(self) -> int:
        """Total training iterations across all stages."""
        return sum(s.iterations for s in self.stages)
    
    def save_schedule(self, path: str):
        """Save curriculum schedule to file."""
        import json
        from pathlib import Path
        
        schedule_data = {
            "mode": self.mode.value,
            "total_stages": len(self.stages),
            "total_iterations": self.total_iterations(),
            "stages": [
                {
                    "stage_id": s.stage_id,
                    "task_ids": s.task_ids,
                    "level": s.level,
                    "iterations": s.iterations,
                    "learning_rate": s.learning_rate,
                    "group_size": s.group_size,
                    "max_steps": s.max_steps,
                }
                for s in self.stages
            ],
        }
        
        Path(path).write_text(json.dumps(schedule_data, indent=2))
        logger.info(f"Saved curriculum schedule to {path}")


def create_curriculum(
    tasks: List[Dict[str, Any]],
    mode: str = "single_progressive",
    iterations_per_stage: int = 5,
    max_levels: int = 5,
    # Hyperparameter schedule
    initial_lr: float = 4e-5,
    lr_decay: float = 0.95,
    initial_group_size: int = 2,
    initial_max_steps: int = 20,
    max_steps_increase: int = 10,
) -> CurriculumScheduler:
    """
    Factory function to create curriculum scheduler.
    
    Args:
        tasks: List of task metadata
        mode: Curriculum mode (single_progressive, multi_level_locked, full, random)
        iterations_per_stage: Training iterations per stage
        max_levels: Maximum levels per game
        initial_lr: Initial learning rate
        lr_decay: LR decay per stage
        initial_group_size: Initial GRPO group size
        initial_max_steps: Initial max steps per episode
        max_steps_increase: Increase max steps by this each stage
    
    Returns:
        CurriculumScheduler instance
    """
    mode_enum = CurriculumMode(mode)
    
    hyperparam_schedule = HyperparamSchedule(
        initial_lr=initial_lr,
        lr_decay=lr_decay,
        initial_group_size=initial_group_size,
        initial_max_steps=initial_max_steps,
        max_steps_increase=max_steps_increase,
    )
    
    return CurriculumScheduler(
        tasks=tasks,
        mode=mode_enum,
        iterations_per_stage=iterations_per_stage,
        hyperparam_schedule=hyperparam_schedule,
        max_levels=max_levels,
    )
