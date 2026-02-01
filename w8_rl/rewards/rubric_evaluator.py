"""
LLM-based rubric evaluation for partial credit rewards.

Evaluates rubric facts against agent patches using LLM judgment,
enabling dense reward signals for SWE-bench training.

Research basis:
- SWE-RM (Dec 2025): Execution-free reward models improve accuracy by +10%
- Partial credit enables learning from near-correct solutions
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any

from .rubric_generator import Fact, FactGroup, Rubric

logger = logging.getLogger(__name__)


@dataclass
class FactEvaluation:
    """Evaluation result for a single fact."""

    fact_id: str
    satisfied: bool
    confidence: float  # 0.0-1.0
    reasoning: str
    weight: float = 1.0  # Inherited from Fact

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "satisfied": self.satisfied,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactEvaluation":
        return cls(
            fact_id=data["fact_id"],
            satisfied=data["satisfied"],
            confidence=data.get("confidence", 1.0),
            reasoning=data.get("reasoning", ""),
            weight=data.get("weight", 1.0),
        )


@dataclass
class RubricEvaluation:
    """Complete evaluation of a rubric against a patch."""

    task_id: str
    fact_evaluations: list[FactEvaluation] = field(default_factory=list)
    error: str | None = None

    @property
    def partial_credit(self) -> float:
        """
        Compute weighted partial credit score (0.0-1.0).

        Returns satisfied_weight / total_weight.
        """
        if not self.fact_evaluations:
            return 0.0

        total_weight = sum(f.weight for f in self.fact_evaluations)
        if total_weight == 0:
            return 0.0

        satisfied_weight = sum(
            f.weight * f.confidence
            for f in self.fact_evaluations
            if f.satisfied
        )
        return satisfied_weight / total_weight

    @property
    def strict_partial_credit(self) -> float:
        """
        Compute strict partial credit (no confidence weighting).

        Returns satisfied_count / total_count.
        """
        if not self.fact_evaluations:
            return 0.0

        satisfied = sum(1 for f in self.fact_evaluations if f.satisfied)
        return satisfied / len(self.fact_evaluations)

    @property
    def is_complete(self) -> bool:
        """True if all facts are satisfied."""
        if not self.fact_evaluations:
            return False
        return all(f.satisfied for f in self.fact_evaluations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "fact_evaluations": [f.to_dict() for f in self.fact_evaluations],
            "partial_credit": self.partial_credit,
            "strict_partial_credit": self.strict_partial_credit,
            "is_complete": self.is_complete,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RubricEvaluation":
        return cls(
            task_id=data["task_id"],
            fact_evaluations=[
                FactEvaluation.from_dict(f)
                for f in data.get("fact_evaluations", [])
            ],
            error=data.get("error"),
        )


# Prompt template for fact evaluation
FACT_EVALUATION_PROMPT = '''You are evaluating a code patch for a software engineering bug fix.

## Task Description
{problem_statement}

## Agent's Patch
```diff
{agent_patch}
```

## Test Output (if available)
{test_output}

## Facts to Evaluate
Evaluate each fact and determine if the patch satisfies it.

{facts_list}

## Response Format
Respond with a JSON array. For each fact, provide:
- fact_id: The fact identifier
- satisfied: true if the patch satisfies this requirement, false otherwise
- confidence: 0.0-1.0 confidence in your judgment
- reasoning: Brief explanation (1-2 sentences)

Example:
```json
[
  {{"fact_id": "test_1", "satisfied": true, "confidence": 0.95, "reasoning": "The patch modifies the correct function and handles the edge case."}},
  {{"fact_id": "test_2", "satisfied": false, "confidence": 0.80, "reasoning": "The patch does not handle the null input case."}}
]
```

IMPORTANT: Output ONLY valid JSON, no other text.'''


class RubricEvaluator:
    """
    Evaluates rubric facts against patches using LLM judgment.

    Uses Gemini via Vertex AI for evaluation.
    Provides partial credit rewards for RL training.
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        project_id: str | None = None,
        location: str = "us-central1",
        temperature: float = 0.1,  # Low temperature for consistent evaluation
    ):
        """
        Initialize evaluator.

        Args:
            model: Gemini model to use
            project_id: GCP project ID (defaults to GOOGLE_CLOUD_PROJECT)
            location: Vertex AI location
            temperature: Generation temperature (low for consistency)
        """
        self.model = model
        self.project_id = project_id
        self.location = location
        self.temperature = temperature
        self._client = None

    def _get_client(self):
        """Lazy-load Gemini client via Vertex AI."""
        if self._client is None:
            try:
                import os

                import vertexai
                from vertexai.generative_models import GenerativeModel

                project = self.project_id
                if project is None:
                    project = os.environ.get("GOOGLE_CLOUD_PROJECT")

                if project is None:
                    logger.warning(
                        "GOOGLE_CLOUD_PROJECT not set. "
                        "Rubric evaluation may fail."
                    )

                vertexai.init(project=project, location=self.location)
                self._client = GenerativeModel(self.model)
                logger.info(
                    f"RubricEvaluator initialized: project={project}, "
                    f"model={self.model}"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini client: {e}")
                self._client = None
        return self._client

    async def evaluate_facts(
        self,
        rubric: Rubric,
        agent_patch: str,
        problem_statement: str,
        test_output: str | None = None,
    ) -> RubricEvaluation:
        """
        Evaluate rubric facts against an agent's patch.

        Args:
            rubric: Rubric with fact groups to evaluate
            agent_patch: Git diff of agent's patch
            problem_statement: Task description
            test_output: Optional test execution output

        Returns:
            RubricEvaluation with fact-by-fact results
        """
        evaluation = RubricEvaluation(task_id=rubric.task_id)

        # Collect all facts from all groups
        all_facts: list[Fact] = []
        for group in rubric.fact_groups:
            all_facts.extend(group.facts)

        if not all_facts:
            evaluation.error = "No facts in rubric"
            return evaluation

        # Handle empty patch
        if not agent_patch or not agent_patch.strip():
            # All facts fail if no patch
            for fact in all_facts:
                evaluation.fact_evaluations.append(
                    FactEvaluation(
                        fact_id=fact.id,
                        satisfied=False,
                        confidence=1.0,
                        reasoning="No patch provided",
                        weight=fact.weight,
                    )
                )
            return evaluation

        # Build facts list for prompt
        facts_list = "\n".join(
            f"- **{fact.id}**: {fact.description} (weight: {fact.weight})"
            for fact in all_facts
        )

        prompt = FACT_EVALUATION_PROMPT.format(
            problem_statement=problem_statement,
            agent_patch=agent_patch[:10000],  # Truncate large patches
            test_output=test_output[:5000] if test_output else "Not available",
            facts_list=facts_list,
        )

        # Call LLM
        response_data = await self._generate_with_llm(prompt)

        if response_data is None:
            # Fallback: conservative evaluation (all facts uncertain)
            logger.warning("LLM evaluation failed, using fallback")
            for fact in all_facts:
                evaluation.fact_evaluations.append(
                    FactEvaluation(
                        fact_id=fact.id,
                        satisfied=False,
                        confidence=0.5,
                        reasoning="LLM evaluation unavailable",
                        weight=fact.weight,
                    )
                )
            evaluation.error = "LLM evaluation failed"
            return evaluation

        # Parse response
        try:
            # Create lookup for fact weights
            fact_weights = {fact.id: fact.weight for fact in all_facts}

            for item in response_data:
                fact_id = item.get("fact_id", "unknown")
                fact_eval = FactEvaluation(
                    fact_id=fact_id,
                    satisfied=item.get("satisfied", False),
                    confidence=min(1.0, max(0.0, item.get("confidence", 0.5))),
                    reasoning=item.get("reasoning", ""),
                    weight=fact_weights.get(fact_id, 1.0),
                )
                evaluation.fact_evaluations.append(fact_eval)

            # Check for missing facts
            evaluated_ids = {f.fact_id for f in evaluation.fact_evaluations}
            for fact in all_facts:
                if fact.id not in evaluated_ids:
                    logger.warning(f"Fact {fact.id} not evaluated, marking as failed")
                    evaluation.fact_evaluations.append(
                        FactEvaluation(
                            fact_id=fact.id,
                            satisfied=False,
                            confidence=0.5,
                            reasoning="Not evaluated by LLM",
                            weight=fact.weight,
                        )
                    )

        except Exception as e:
            evaluation.error = f"Response parsing error: {e}"
            logger.error(f"Failed to parse LLM response: {e}")

        return evaluation

    async def _generate_with_llm(self, prompt: str) -> list[dict[str, Any]] | None:
        """
        Generate evaluation using LLM.

        Returns:
            Parsed JSON response (list of fact evaluations) or None if failed
        """
        client = self._get_client()
        if client is None:
            return None

        try:
            from vertexai.generative_models import GenerationConfig

            config = GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=4096,
            )

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: client.generate_content(prompt, generation_config=config),
            )

            text = response.text

            # Extract JSON from response
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            return json.loads(text.strip())

        except Exception as e:
            logger.warning(f"LLM generation failed: {e}")
            return None

    async def evaluate_batch(
        self,
        evaluations: list[tuple[Rubric, str, str, str | None]],
    ) -> list[RubricEvaluation]:
        """
        Evaluate multiple patches in parallel.

        Args:
            evaluations: List of (rubric, agent_patch, problem_statement, test_output) tuples

        Returns:
            List of RubricEvaluation results
        """
        tasks = [
            self.evaluate_facts(rubric, patch, problem, test_output)
            for rubric, patch, problem, test_output in evaluations
        ]
        return await asyncio.gather(*tasks)


def compute_rubric_reward(
    evaluation: RubricEvaluation | None,
    use_confidence: bool = True,
) -> float:
    """
    Convert rubric evaluation to reward signal.

    Args:
        evaluation: RubricEvaluation result
        use_confidence: If True, weight by confidence; otherwise strict 0/1

    Returns:
        Reward value in [0.0, 1.0]
    """
    if evaluation is None:
        return 0.0

    if evaluation.error and not evaluation.fact_evaluations:
        return 0.0

    if use_confidence:
        return evaluation.partial_credit
    else:
        return evaluation.strict_partial_credit
