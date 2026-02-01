"""
Tests for action repetition detection via perceptual hash.

This feature detects when an agent is stuck producing identical screenshots
and terminates the episode early to prevent wasted compute.
"""

import asyncio
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock

import imagehash
from PIL import Image

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.env_actor import EnvActorBase, EnvState


def create_test_image(color: tuple = (255, 255, 255), size: tuple = (100, 100)) -> Image.Image:
    """Create a test image with specified color."""
    return Image.new("RGB", size, color)


def image_to_bytes(img: Image.Image, format: str = "PNG") -> bytes:
    """Convert PIL image to bytes."""
    buffer = BytesIO()
    img.save(buffer, format=format)
    return buffer.getvalue()


class TestActionRepetitionDetection:
    """Tests for action repetition detection."""

    def test_perceptual_hash_identical_images(self):
        """Test that identical images have hash difference of 0."""
        img1 = create_test_image((128, 128, 128))
        img2 = create_test_image((128, 128, 128))

        hash1 = imagehash.phash(img1)
        hash2 = imagehash.phash(img2)

        assert hash1 - hash2 == 0, "Identical images should have 0 hash difference"

    def test_perceptual_hash_different_images(self):
        """Test that very different images have high hash difference."""
        img1 = create_test_image((0, 0, 0))  # Black
        img2 = create_test_image((255, 255, 255))  # White

        hash1 = imagehash.phash(img1)
        hash2 = imagehash.phash(img2)

        # Black and white images should have significant difference
        assert hash1 - hash2 > 5, "Different images should have hash difference > 5"

    def test_perceptual_hash_similar_images(self):
        """Test that slightly different images have small hash difference."""
        img1 = create_test_image((128, 128, 128))
        img2 = create_test_image((130, 128, 128))  # Slightly different

        hash1 = imagehash.phash(img1)
        hash2 = imagehash.phash(img2)

        # Similar images should have small difference (within threshold)
        assert hash1 - hash2 <= 5, "Similar images should have hash difference <= 5"

    def test_env_actor_repetition_tracking_initialization(self):
        """Test that EnvActorBase initializes repetition tracking."""
        config = RolloutConfig(max_repetitions=5)
        actor = EnvActorBase(env_id=1, config=config)

        assert actor._previous_screenshot_hash is None
        assert actor._repetition_count == 0
        assert actor._max_repetitions == 5

    def test_env_actor_repetition_reset_on_episode_start(self):
        """Test that repetition tracking is reset on new episode."""
        config = RolloutConfig()
        actor = EnvActorBase(env_id=1, config=config)

        # Simulate some state
        actor._previous_screenshot_hash = imagehash.phash(create_test_image())
        actor._repetition_count = 2
        actor.state = EnvState.READY

        # Mock methods to avoid actual execution
        actor._reset_environment = AsyncMock()
        actor._load_task = AsyncMock()
        actor._produce_observation = AsyncMock()
        actor._early_stop = MagicMock()
        actor._early_stop.reset = MagicMock()

        # Start new episode
        asyncio.run(actor.start_episode("test_task", {}))

        # Verify reset
        assert actor._previous_screenshot_hash is None
        assert actor._repetition_count == 0

    def test_env_metrics_stuck_loop_counter(self):
        """Test that stuck_loop_terminations counter exists in metrics."""
        config = RolloutConfig()
        actor = EnvActorBase(env_id=1, config=config)

        assert hasattr(actor.metrics, "stuck_loop_terminations")
        assert actor.metrics.stuck_loop_terminations == 0


class TestRubricGenerator:
    """Tests for rubric generation."""

    def test_compute_max_steps_from_difficulty(self):
        """Test difficulty -> max_steps mapping."""
        from w8_rl.rewards.rubric_generator import compute_max_steps_from_difficulty

        # Easy tasks (1-3 facts) -> 10 steps
        assert compute_max_steps_from_difficulty(1) == 10
        assert compute_max_steps_from_difficulty(2) == 10
        assert compute_max_steps_from_difficulty(3) == 10

        # Medium tasks (4-6 facts) -> 20 steps
        assert compute_max_steps_from_difficulty(4) == 20
        assert compute_max_steps_from_difficulty(5) == 20
        assert compute_max_steps_from_difficulty(6) == 20

        # Hard tasks (7+ facts) -> 30 steps
        assert compute_max_steps_from_difficulty(7) == 30
        assert compute_max_steps_from_difficulty(10) == 30
        assert compute_max_steps_from_difficulty(15) == 30

    def test_rubric_difficulty_property(self):
        """Test that Rubric.difficulty returns total fact count."""
        from w8_rl.rewards.rubric_generator import Fact, FactGroup, Rubric

        rubric = Rubric(
            task_id="test",
            task_type="swe-bench",
            fact_groups=[
                FactGroup(name="group1", facts=[
                    Fact(id="f1", description="Fact 1"),
                    Fact(id="f2", description="Fact 2"),
                ]),
                FactGroup(name="group2", facts=[
                    Fact(id="f3", description="Fact 3"),
                ]),
            ],
        )

        assert rubric.difficulty == 3  # 2 + 1 facts

    def test_rubric_serialization(self):
        """Test Rubric to_dict and from_dict."""
        from w8_rl.rewards.rubric_generator import Fact, FactGroup, Rubric

        original = Rubric(
            task_id="test_task",
            task_type="design2code",
            fact_groups=[
                FactGroup(name="layout", facts=[
                    Fact(id="structure", description="Page structure matches", weight=0.5),
                ]),
            ],
        )

        # Serialize and deserialize
        data = original.to_dict()
        restored = Rubric.from_dict(data)

        assert restored.task_id == original.task_id
        assert restored.task_type == original.task_type
        assert len(restored.fact_groups) == 1
        assert restored.fact_groups[0].name == "layout"
        assert len(restored.fact_groups[0].facts) == 1
        assert restored.fact_groups[0].facts[0].id == "structure"


class TestDatasetDifficultyFiltering:
    """Tests for difficulty-based filtering in W8RLRLDataset."""

    def test_filter_by_difficulty_min(self):
        """Test filtering by minimum difficulty."""
        from w8_rl.tinker.dataset import W8RLRLDataset

        tasks = [
            {"instance_id": "easy", "difficulty": 2},
            {"instance_id": "medium", "difficulty": 5},
            {"instance_id": "hard", "difficulty": 8},
        ]

        filtered = W8RLRLDataset._filter_by_difficulty(tasks, min_difficulty=4, max_difficulty=None)

        assert len(filtered) == 2
        assert filtered[0]["instance_id"] == "medium"
        assert filtered[1]["instance_id"] == "hard"

    def test_filter_by_difficulty_max(self):
        """Test filtering by maximum difficulty."""
        from w8_rl.tinker.dataset import W8RLRLDataset

        tasks = [
            {"instance_id": "easy", "difficulty": 2},
            {"instance_id": "medium", "difficulty": 5},
            {"instance_id": "hard", "difficulty": 8},
        ]

        filtered = W8RLRLDataset._filter_by_difficulty(tasks, min_difficulty=None, max_difficulty=6)

        assert len(filtered) == 2
        assert filtered[0]["instance_id"] == "easy"
        assert filtered[1]["instance_id"] == "medium"

    def test_filter_by_difficulty_range(self):
        """Test filtering by difficulty range."""
        from w8_rl.tinker.dataset import W8RLRLDataset

        tasks = [
            {"instance_id": "easy", "difficulty": 2},
            {"instance_id": "medium", "difficulty": 5},
            {"instance_id": "hard", "difficulty": 8},
        ]

        filtered = W8RLRLDataset._filter_by_difficulty(tasks, min_difficulty=3, max_difficulty=6)

        assert len(filtered) == 1
        assert filtered[0]["instance_id"] == "medium"

    def test_filter_includes_tasks_without_difficulty(self):
        """Test that tasks without difficulty field are included (treated as 0)."""
        from w8_rl.tinker.dataset import W8RLRLDataset

        tasks = [
            {"instance_id": "no_difficulty"},  # No difficulty field
            {"instance_id": "with_difficulty", "difficulty": 5},
        ]

        # Min difficulty 0 should include task without difficulty
        filtered = W8RLRLDataset._filter_by_difficulty(tasks, min_difficulty=0, max_difficulty=None)
        assert len(filtered) == 2

        # Min difficulty 1 should exclude task without difficulty
        filtered = W8RLRLDataset._filter_by_difficulty(tasks, min_difficulty=1, max_difficulty=None)
        assert len(filtered) == 1
        assert filtered[0]["instance_id"] == "with_difficulty"
