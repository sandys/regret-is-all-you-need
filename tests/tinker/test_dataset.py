"""Tests for W8RLEnvGroupBuilder and W8RLRLDataset."""

import pytest
from unittest.mock import MagicMock, patch

from w8_rl.tinker.dataset import W8RLEnvGroupBuilder, W8RLRLDataset
from w8_rl.tinker.renderer import W8RLRenderer


class TestW8RLEnvGroupBuilder:
    """Tests for W8RLEnvGroupBuilder."""

    def test_init_stores_params(self):
        """Constructor should store parameters."""
        renderer = W8RLRenderer(tokenizer=None)
        task_payload = {"task_type": "design2code", "instance_id": "test_0000"}

        builder = W8RLEnvGroupBuilder(
            task_id="test_0000",
            task_payload=task_payload,
            renderer=renderer,
            group_size=4,
            max_tokens=2048,
        )

        assert builder.task_id == "test_0000"
        assert builder.group_size == 4
        assert builder.max_tokens == 2048

    def test_logging_tags(self):
        """logging_tags should return task_id."""
        renderer = W8RLRenderer(tokenizer=None)
        builder = W8RLEnvGroupBuilder(
            task_id="test_0001",
            task_payload={},
            renderer=renderer,
        )

        tags = builder.logging_tags()
        assert "test_0001" in tags

    @patch("w8_rl.tinker.dataset.W8RLEnvGroupBuilder._create_env_actor")
    def test_make_envs_creates_correct_count(self, mock_create):
        """make_envs should create group_size environments."""
        mock_create.return_value = MagicMock()
        renderer = W8RLRenderer(tokenizer=None)

        builder = W8RLEnvGroupBuilder(
            task_id="test_0002",
            task_payload={},
            renderer=renderer,
            group_size=3,
        )

        envs = builder.make_envs()

        assert len(envs) == 3
        assert mock_create.call_count == 3


class TestW8RLRLDataset:
    """Tests for W8RLRLDataset."""

    def test_init_stores_params(self):
        """Constructor should store parameters."""
        renderer = W8RLRenderer(tokenizer=None)
        tasks = [
            {"instance_id": "task_0000"},
            {"instance_id": "task_0001"},
        ]

        dataset = W8RLRLDataset(
            tasks=tasks,
            renderer=renderer,
            group_size=4,
            batch_size=2,
            shuffle=False,
        )

        assert dataset.group_size == 4
        assert dataset.batch_size == 2
        assert len(dataset.tasks) == 2

    def test_len_returns_batch_count(self):
        """__len__ should return number of batches."""
        renderer = W8RLRenderer(tokenizer=None)
        tasks = [{"instance_id": f"task_{i}"} for i in range(10)]

        # 10 tasks, batch_size=3 -> ceil(10/3) = 4 batches
        dataset = W8RLRLDataset(
            tasks=tasks,
            renderer=renderer,
            batch_size=3,
            shuffle=False,
        )

        assert len(dataset) == 4

    def test_len_empty_dataset(self):
        """Empty dataset should have length 0."""
        renderer = W8RLRenderer(tokenizer=None)
        dataset = W8RLRLDataset(
            tasks=[],
            renderer=renderer,
            batch_size=4,
        )

        assert len(dataset) == 0

    def test_get_batch_returns_builders(self):
        """get_batch should return list of EnvGroupBuilders."""
        renderer = W8RLRenderer(tokenizer=None)
        tasks = [
            {"instance_id": "task_0000"},
            {"instance_id": "task_0001"},
            {"instance_id": "task_0002"},
        ]

        dataset = W8RLRLDataset(
            tasks=tasks,
            renderer=renderer,
            batch_size=2,
            shuffle=False,
        )

        batch = dataset.get_batch(0)

        assert len(batch) == 2
        assert isinstance(batch[0], W8RLEnvGroupBuilder)
        assert batch[0].task_id == "task_0000"
        assert batch[1].task_id == "task_0001"

    def test_get_batch_wraps_around(self):
        """get_batch should wrap around for batches beyond dataset size."""
        renderer = W8RLRenderer(tokenizer=None)
        tasks = [{"instance_id": f"task_{i:04d}"} for i in range(3)]

        dataset = W8RLRLDataset(
            tasks=tasks,
            renderer=renderer,
            batch_size=2,
            shuffle=False,
        )

        # Batch 0: tasks 0, 1
        # Batch 1: tasks 2, 0 (wraps)
        batch1 = dataset.get_batch(1)
        assert len(batch1) == 2
        assert batch1[0].task_id == "task_0002"

    def test_iter_yields_batches(self):
        """__iter__ should yield all batches."""
        renderer = W8RLRenderer(tokenizer=None)
        tasks = [{"instance_id": f"task_{i}"} for i in range(5)]

        dataset = W8RLRLDataset(
            tasks=tasks,
            renderer=renderer,
            batch_size=2,
            shuffle=False,
        )

        batches = list(dataset)

        assert len(batches) == 3  # ceil(5/2) = 3

    def test_shuffle_changes_order(self):
        """Shuffle should change task order (with seed for reproducibility)."""
        renderer = W8RLRenderer(tokenizer=None)
        tasks = [{"instance_id": f"task_{i:04d}"} for i in range(10)]

        # Create with fixed seed for reproducibility
        dataset1 = W8RLRLDataset(
            tasks=tasks.copy(),
            renderer=renderer,
            batch_size=10,
            shuffle=True,
            seed=42,
        )

        # Create without shuffle
        dataset2 = W8RLRLDataset(
            tasks=tasks.copy(),
            renderer=renderer,
            batch_size=10,
            shuffle=False,
        )

        # Get first task IDs
        batch1 = dataset1.get_batch(0)
        batch2 = dataset2.get_batch(0)

        ids1 = [b.task_id for b in batch1]
        ids2 = [b.task_id for b in batch2]

        # Shuffled should be different from original order
        assert ids1 != ids2
