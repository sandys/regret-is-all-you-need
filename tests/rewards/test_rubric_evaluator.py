"""Tests for rubric-based partial credit evaluation."""

import pytest

from w8_rl.rewards.rubric_evaluator import (
    FactEvaluation,
    RubricEvaluation,
    RubricEvaluator,
    compute_rubric_reward,
)
from w8_rl.rewards.rubric_generator import Fact, FactGroup, Rubric


class TestFactEvaluation:
    """Tests for FactEvaluation dataclass."""

    def test_to_dict(self):
        """Test serialization to dict."""
        eval = FactEvaluation(
            fact_id="test_1",
            satisfied=True,
            confidence=0.95,
            reasoning="The patch fixes the issue",
            weight=1.0,
        )
        d = eval.to_dict()

        assert d["fact_id"] == "test_1"
        assert d["satisfied"] is True
        assert d["confidence"] == 0.95
        assert d["reasoning"] == "The patch fixes the issue"
        assert d["weight"] == 1.0

    def test_from_dict(self):
        """Test deserialization from dict."""
        d = {
            "fact_id": "test_2",
            "satisfied": False,
            "confidence": 0.8,
            "reasoning": "Missing edge case",
            "weight": 2.0,
        }
        eval = FactEvaluation.from_dict(d)

        assert eval.fact_id == "test_2"
        assert eval.satisfied is False
        assert eval.confidence == 0.8
        assert eval.reasoning == "Missing edge case"
        assert eval.weight == 2.0


class TestRubricEvaluation:
    """Tests for RubricEvaluation dataclass."""

    def test_partial_credit_empty(self):
        """Empty evaluations should return 0.0."""
        eval = RubricEvaluation(task_id="test")
        assert eval.partial_credit == 0.0

    def test_partial_credit_all_satisfied(self):
        """All satisfied facts should return 1.0."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=1.0, reasoning="", weight=1.0),
                FactEvaluation("f2", satisfied=True, confidence=1.0, reasoning="", weight=1.0),
            ],
        )
        assert eval.partial_credit == 1.0

    def test_partial_credit_none_satisfied(self):
        """No satisfied facts should return 0.0."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=False, confidence=1.0, reasoning="", weight=1.0),
                FactEvaluation("f2", satisfied=False, confidence=1.0, reasoning="", weight=1.0),
            ],
        )
        assert eval.partial_credit == 0.0

    def test_partial_credit_half_satisfied(self):
        """Half satisfied facts with equal weight should return 0.5."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=1.0, reasoning="", weight=1.0),
                FactEvaluation("f2", satisfied=False, confidence=1.0, reasoning="", weight=1.0),
            ],
        )
        assert eval.partial_credit == 0.5

    def test_partial_credit_weighted(self):
        """Weighted facts should affect partial credit proportionally."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=1.0, reasoning="", weight=3.0),
                FactEvaluation("f2", satisfied=False, confidence=1.0, reasoning="", weight=1.0),
            ],
        )
        # 3.0 / (3.0 + 1.0) = 0.75
        assert eval.partial_credit == 0.75

    def test_partial_credit_with_confidence(self):
        """Confidence should weight the satisfied score."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=0.5, reasoning="", weight=1.0),
                FactEvaluation("f2", satisfied=True, confidence=1.0, reasoning="", weight=1.0),
            ],
        )
        # (0.5 * 1.0 + 1.0 * 1.0) / 2.0 = 0.75
        assert eval.partial_credit == 0.75

    def test_strict_partial_credit(self):
        """Strict partial credit should not weight by confidence."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=0.5, reasoning="", weight=1.0),
                FactEvaluation("f2", satisfied=True, confidence=1.0, reasoning="", weight=1.0),
            ],
        )
        # Both are satisfied, so 2/2 = 1.0
        assert eval.strict_partial_credit == 1.0

    def test_is_complete(self):
        """is_complete should be True only if all facts are satisfied."""
        eval_complete = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=1.0, reasoning="", weight=1.0),
                FactEvaluation("f2", satisfied=True, confidence=0.5, reasoning="", weight=1.0),
            ],
        )
        assert eval_complete.is_complete is True

        eval_incomplete = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=1.0, reasoning="", weight=1.0),
                FactEvaluation("f2", satisfied=False, confidence=1.0, reasoning="", weight=1.0),
            ],
        )
        assert eval_incomplete.is_complete is False

    def test_to_dict(self):
        """Test serialization to dict."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=1.0, reasoning="ok", weight=1.0),
            ],
        )
        d = eval.to_dict()

        assert d["task_id"] == "test"
        assert d["partial_credit"] == 1.0
        assert d["is_complete"] is True
        assert len(d["fact_evaluations"]) == 1


class TestComputeRubricReward:
    """Tests for compute_rubric_reward function."""

    def test_none_evaluation(self):
        """None evaluation should return 0.0."""
        assert compute_rubric_reward(None) == 0.0

    def test_error_with_no_evaluations(self):
        """Error with no evaluations should return 0.0."""
        eval = RubricEvaluation(task_id="test", error="LLM failed")
        assert compute_rubric_reward(eval) == 0.0

    def test_with_confidence(self):
        """With confidence enabled, should use partial_credit."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=0.8, reasoning="", weight=1.0),
            ],
        )
        # partial_credit = 0.8 * 1.0 / 1.0 = 0.8
        assert compute_rubric_reward(eval, use_confidence=True) == 0.8

    def test_without_confidence(self):
        """Without confidence, should use strict_partial_credit."""
        eval = RubricEvaluation(
            task_id="test",
            fact_evaluations=[
                FactEvaluation("f1", satisfied=True, confidence=0.8, reasoning="", weight=1.0),
            ],
        )
        # strict = 1/1 = 1.0
        assert compute_rubric_reward(eval, use_confidence=False) == 1.0


class TestRubricEvaluator:
    """Tests for RubricEvaluator class."""

    @pytest.fixture
    def sample_rubric(self) -> Rubric:
        """Create a sample rubric for testing."""
        return Rubric(
            task_id="test_task",
            task_type="swe-bench",
            fact_groups=[
                FactGroup(
                    name="correctness",
                    facts=[
                        Fact(id="f1", description="The fix handles the edge case", weight=1.0),
                        Fact(id="f2", description="No regression introduced", weight=1.0),
                    ],
                ),
            ],
        )

    def test_evaluate_empty_patch(self, sample_rubric):
        """Empty patch should fail all facts."""
        import asyncio
        evaluator = RubricEvaluator()
        result = asyncio.run(evaluator.evaluate_facts(
            rubric=sample_rubric,
            agent_patch="",
            problem_statement="Fix the bug",
        ))

        assert result.task_id == "test_task"
        assert len(result.fact_evaluations) == 2
        assert all(not f.satisfied for f in result.fact_evaluations)

    def test_evaluate_no_facts(self):
        """Rubric with no facts should return error."""
        import asyncio
        evaluator = RubricEvaluator()
        empty_rubric = Rubric(task_id="empty", task_type="swe-bench", fact_groups=[])

        result = asyncio.run(evaluator.evaluate_facts(
            rubric=empty_rubric,
            agent_patch="diff --git a/file.py",
            problem_statement="Fix the bug",
        ))

        assert result.error == "No facts in rubric"
        assert len(result.fact_evaluations) == 0
