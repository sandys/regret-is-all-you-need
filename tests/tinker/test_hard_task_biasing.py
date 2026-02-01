"""Tests for hard task biasing in W8RLRLDataset."""

import pytest
from unittest.mock import MagicMock

from w8_rl.tinker.dataset import W8RLRLDataset


class TestHardTaskBiasing:
    """Tests for difficulty-weighted sampling."""

    @pytest.fixture
    def mock_renderer(self):
        """Create a mock renderer."""
        return MagicMock()

    @pytest.fixture
    def sample_tasks(self) -> list[dict]:
        """Create sample tasks with varying difficulties."""
        tasks = []
        # 5 easy tasks (difficulty 1-4)
        for i in range(5):
            tasks.append({
                "instance_id": f"easy_task_{i}",
                "difficulty": i % 4 + 1,  # 1, 2, 3, 4
            })
        # 5 hard tasks (difficulty 5-9)
        for i in range(5):
            tasks.append({
                "instance_id": f"hard_task_{i}",
                "difficulty": i + 5,  # 5, 6, 7, 8, 9
            })
        return tasks

    def test_task_splitting(self, mock_renderer, sample_tasks):
        """Tasks should be split into easy and hard buckets."""
        dataset = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            hard_threshold=5,
            shuffle=False,
        )

        assert len(dataset._easy_tasks) == 5
        assert len(dataset._hard_tasks) == 5

        # Verify easy tasks have difficulty < 5
        for task in dataset._easy_tasks:
            assert task["difficulty"] < 5

        # Verify hard tasks have difficulty >= 5
        for task in dataset._hard_tasks:
            assert task["difficulty"] >= 5

    def test_custom_threshold(self, mock_renderer, sample_tasks):
        """Custom hard_threshold should adjust bucket splitting."""
        dataset = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            hard_threshold=3,  # Lower threshold
            shuffle=False,
        )

        # With threshold=3: difficulties 1,2 are easy; 3,4,5,6,7,8,9 are hard
        # Note: sample_tasks has difficulty pattern (i % 4 + 1) = 1,2,3,4,1 for easy
        # So easy tasks have difficulties 1,2,1 (< 3) = 3 tasks
        assert len(dataset._easy_tasks) == 3  # Difficulty 1, 2, 1
        assert len(dataset._hard_tasks) == 7  # Difficulties 3,4 and all 5-9

    def test_weighted_sampling_produces_hard_bias(self, mock_renderer, sample_tasks):
        """Weighted sampling should favor hard tasks."""
        dataset = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=100,  # Large batch to see distribution
            hard_task_bias=0.7,
            hard_threshold=5,
            weighted_sampling=True,
            seed=42,  # Reproducible
        )

        # Get 10 batches and count hard vs easy tasks
        hard_count = 0
        easy_count = 0

        for _ in range(10):
            batch = dataset._get_batch_weighted(0)
            for task in batch:
                if task["difficulty"] >= 5:
                    hard_count += 1
                else:
                    easy_count += 1

        total = hard_count + easy_count
        hard_ratio = hard_count / total

        # With 70% hard bias, should be approximately 70% hard
        # Allow some variance (0.6 to 0.8)
        assert 0.6 <= hard_ratio <= 0.8, f"Hard ratio {hard_ratio:.2f} not in expected range"

    def test_uniform_sampling_is_uniform(self, mock_renderer, sample_tasks):
        """Uniform sampling should not bias toward hard tasks."""
        dataset = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            weighted_sampling=False,  # Uniform
            shuffle=False,
        )

        # Uniform sampling just takes sequential tasks
        batch = dataset._get_batch_uniform(0)
        assert len(batch) == 2

        # First batch should be first 2 tasks
        assert batch[0]["instance_id"] == "easy_task_0"
        assert batch[1]["instance_id"] == "easy_task_1"

    def test_weighted_sampling_disabled(self, mock_renderer, sample_tasks):
        """When weighted_sampling=False, should use uniform sampling."""
        dataset = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            weighted_sampling=False,
            shuffle=False,
        )

        # get_batch should use uniform when weighted_sampling=False
        builders = dataset.get_batch(0)
        assert len(builders) == 2

    def test_weighted_sampling_with_only_hard_tasks(self, mock_renderer):
        """Should work when only hard tasks exist."""
        hard_only_tasks = [
            {"instance_id": f"hard_{i}", "difficulty": 10}
            for i in range(5)
        ]

        dataset = W8RLRLDataset(
            tasks=hard_only_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            hard_task_bias=0.7,
            hard_threshold=5,
            weighted_sampling=True,
        )

        # Should still work - falls back to available tasks
        batch = dataset._get_batch_weighted(0)
        assert len(batch) == 2

    def test_weighted_sampling_with_only_easy_tasks(self, mock_renderer):
        """Should work when only easy tasks exist."""
        easy_only_tasks = [
            {"instance_id": f"easy_{i}", "difficulty": 1}
            for i in range(5)
        ]

        dataset = W8RLRLDataset(
            tasks=easy_only_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            hard_task_bias=0.7,
            hard_threshold=5,
            weighted_sampling=True,
        )

        # Should still work - falls back to easy tasks
        batch = dataset._get_batch_weighted(0)
        assert len(batch) == 2

    def test_default_parameters(self, mock_renderer, sample_tasks):
        """Default parameters should enable weighted sampling with 70% hard bias."""
        dataset = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            # Using defaults: hard_task_bias=0.7, hard_threshold=5, weighted_sampling=True
        )

        assert dataset.hard_task_bias == 0.7
        assert dataset.hard_threshold == 5
        assert dataset.weighted_sampling is True

    def test_reproducibility_with_seed(self, mock_renderer, sample_tasks):
        """Same seed should produce same batches."""
        dataset1 = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=5,
            weighted_sampling=True,
            seed=12345,
        )

        dataset2 = W8RLRLDataset(
            tasks=sample_tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=5,
            weighted_sampling=True,
            seed=12345,
        )

        batch1 = dataset1._get_batch_weighted(0)
        batch2 = dataset2._get_batch_weighted(0)

        # Same seed should produce same results
        assert [t["instance_id"] for t in batch1] == [t["instance_id"] for t in batch2]

    def test_tasks_without_difficulty_field(self, mock_renderer):
        """Tasks without difficulty field should be treated as easy (difficulty=0)."""
        tasks = [
            {"instance_id": "no_difficulty"},
            {"instance_id": "with_difficulty", "difficulty": 10},
        ]

        dataset = W8RLRLDataset(
            tasks=tasks,
            renderer=mock_renderer,
            group_size=1,
            batch_size=2,
            hard_threshold=5,
            shuffle=False,
        )

        # Task without difficulty should be in easy bucket
        assert len(dataset._easy_tasks) == 1
        assert dataset._easy_tasks[0]["instance_id"] == "no_difficulty"

        assert len(dataset._hard_tasks) == 1
        assert dataset._hard_tasks[0]["instance_id"] == "with_difficulty"
