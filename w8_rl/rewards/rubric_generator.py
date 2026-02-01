"""
LLM-based rubric generation for RL training.

Generates evaluation rubrics with fact groups for:
- SWE-bench tasks (from problem statement + test context)
- Design2Code tasks (from task description + reference image)

Rubrics enable:
- Difficulty classification (total facts across groups)
- Dense reward signals via partial credit
- Task decomposition for curriculum learning
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Fact:
    """Single evaluation criterion."""

    id: str
    description: str
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Fact":
        return cls(
            id=data["id"],
            description=data["description"],
            weight=data.get("weight", 1.0),
        )


@dataclass
class FactGroup:
    """Group of related evaluation facts."""

    name: str
    facts: list[Fact] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "facts": [f.to_dict() for f in self.facts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactGroup":
        return cls(
            name=data["name"],
            facts=[Fact.from_dict(f) for f in data.get("facts", [])],
        )

    @property
    def fact_count(self) -> int:
        return len(self.facts)


@dataclass
class Rubric:
    """Complete evaluation rubric for a task."""

    task_id: str
    task_type: str  # "swe-bench" or "design2code"
    fact_groups: list[FactGroup] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "fact_groups": [g.to_dict() for g in self.fact_groups],
            "difficulty": self.difficulty,
            "total_weight": self.total_weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rubric":
        return cls(
            task_id=data["task_id"],
            task_type=data["task_type"],
            fact_groups=[FactGroup.from_dict(g) for g in data.get("fact_groups", [])],
        )

    @property
    def difficulty(self) -> int:
        """Total facts across all groups = difficulty level."""
        return sum(g.fact_count for g in self.fact_groups)

    @property
    def total_weight(self) -> float:
        """Sum of all fact weights."""
        return sum(f.weight for g in self.fact_groups for f in g.facts)

    def save(self, path: Path) -> None:
        """Save rubric to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved rubric to {path} (difficulty={self.difficulty})")

    @classmethod
    def load(cls, path: Path) -> "Rubric":
        """Load rubric from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)


# Prompt templates for rubric generation

SWE_BENCH_RUBRIC_PROMPT = '''You are an expert software evaluator. Generate an evaluation rubric for the following bug fix task.

Task ID: {task_id}
Repository: {repo}

Problem Statement:
{problem_statement}

Tests that should pass after fix:
{fail_to_pass}

Generate a JSON rubric with fact groups. Each fact group contains related evaluation criteria.
The rubric should capture what a correct solution must achieve.

Output format:
```json
{{
  "fact_groups": [
    {{
      "name": "group_name",
      "facts": [
        {{"id": "fact_1", "description": "Clear description of what must be true", "weight": 1.0}},
        ...
      ]
    }},
    ...
  ]
}}
```

Guidelines:
- Create 2-4 fact groups covering different aspects (e.g., syntax, correctness, edge_cases, performance)
- Each fact should be independently verifiable
- Weights should sum to approximately 1.0 per group
- Focus on observable outcomes, not implementation details
- Total facts should be 3-10 for reasonable difficulty

Output only valid JSON, no other text.'''

DESIGN2CODE_RUBRIC_PROMPT = '''You are an expert UI/UX evaluator. Generate an evaluation rubric for a Design2Code task.

Task ID: {task_id}

Task Description:
{problem_statement}

The agent must generate HTML/CSS that visually matches a reference screenshot.

Generate a JSON rubric with fact groups. Each fact group contains related evaluation criteria.

Output format:
```json
{{
  "fact_groups": [
    {{
      "name": "group_name",
      "facts": [
        {{"id": "fact_1", "description": "Clear description of what must be true", "weight": 1.0}},
        ...
      ]
    }},
    ...
  ]
}}
```

Guidelines:
- Create fact groups for: layout, content, styling, interactive_elements
- Each fact should be independently verifiable via visual comparison or accessibility tree
- Weights should sum to approximately 1.0 per group
- Total facts should be 4-12 for reasonable difficulty

Output only valid JSON, no other text.'''


class RubricGenerator:
    """
    Generates evaluation rubrics using LLM.

    Uses Gemini via Vertex AI for rubric generation.
    Requires GOOGLE_APPLICATION_CREDENTIALS and GOOGLE_CLOUD_PROJECT env vars.
    Falls back to template-based generation if LLM unavailable.
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        project_id: str | None = None,
        location: str = "us-central1",
    ):
        """
        Initialize generator.

        Args:
            model: Gemini model to use for generation
            project_id: GCP project ID (defaults to GOOGLE_CLOUD_PROJECT env var)
            location: Vertex AI location (defaults to us-central1)
        """
        self.model = model
        self.project_id = project_id
        self.location = location
        self._client = None

    def _get_client(self):
        """Lazy-load Gemini client via Vertex AI."""
        if self._client is None:
            try:
                import os

                import vertexai
                from vertexai.generative_models import GenerativeModel

                # Get project from parameter or environment
                project = self.project_id
                if project is None:
                    project = os.environ.get("GOOGLE_CLOUD_PROJECT")

                if project is None:
                    logger.warning(
                        "GOOGLE_CLOUD_PROJECT not set, Vertex AI may fail. "
                        "Set this env var or pass project_id to RubricGenerator."
                    )

                # Initialize Vertex AI with service account from GOOGLE_APPLICATION_CREDENTIALS
                vertexai.init(project=project, location=self.location)
                self._client = GenerativeModel(self.model)
                logger.info(
                    f"Initialized Vertex AI: project={project}, "
                    f"location={self.location}, model={self.model}"
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini client: {e}")
                self._client = None
        return self._client

    async def generate_swe_bench_rubric(
        self,
        task_id: str,
        problem_statement: str,
        repo: str = "",
        fail_to_pass: list[str] | None = None,
    ) -> Rubric:
        """
        Generate rubric for SWE-bench task.

        Args:
            task_id: Task identifier
            problem_statement: Bug description
            repo: Repository name
            fail_to_pass: List of test names that should pass

        Returns:
            Generated Rubric
        """
        fail_to_pass = fail_to_pass or []
        fail_to_pass_str = "\n".join(f"- {t}" for t in fail_to_pass) or "None specified"

        prompt = SWE_BENCH_RUBRIC_PROMPT.format(
            task_id=task_id,
            repo=repo,
            problem_statement=problem_statement,
            fail_to_pass=fail_to_pass_str,
        )

        rubric_data = await self._generate_with_llm(prompt)
        if rubric_data is None:
            # Fallback to template-based generation
            rubric_data = self._generate_swe_bench_fallback(task_id, fail_to_pass)

        return Rubric(
            task_id=task_id,
            task_type="swe-bench",
            fact_groups=[FactGroup.from_dict(g) for g in rubric_data.get("fact_groups", [])],
        )

    async def generate_design2code_rubric(
        self,
        task_id: str,
        problem_statement: str = "",
    ) -> Rubric:
        """
        Generate rubric for Design2Code task.

        Args:
            task_id: Task identifier
            problem_statement: Task description

        Returns:
            Generated Rubric
        """
        if not problem_statement:
            problem_statement = "Generate HTML/CSS that visually matches the reference screenshot."

        prompt = DESIGN2CODE_RUBRIC_PROMPT.format(
            task_id=task_id,
            problem_statement=problem_statement,
        )

        rubric_data = await self._generate_with_llm(prompt)
        if rubric_data is None:
            # Fallback to template-based generation
            rubric_data = self._generate_design2code_fallback(task_id)

        return Rubric(
            task_id=task_id,
            task_type="design2code",
            fact_groups=[FactGroup.from_dict(g) for g in rubric_data.get("fact_groups", [])],
        )

    async def _generate_with_llm(self, prompt: str) -> dict[str, Any] | None:
        """
        Generate rubric using LLM.

        Returns:
            Parsed JSON response or None if generation failed
        """
        client = self._get_client()
        if client is None:
            return None

        try:
            import asyncio
            # Run sync client in executor
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: client.generate_content(prompt),
            )

            # Extract JSON from response
            text = response.text
            # Handle markdown code blocks
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            return json.loads(text.strip())

        except Exception as e:
            logger.warning(f"LLM generation failed: {e}")
            return None

    def _generate_swe_bench_fallback(
        self,
        task_id: str,
        fail_to_pass: list[str],
    ) -> dict[str, Any]:
        """Template-based fallback for SWE-bench tasks."""
        # Create facts based on test count
        test_facts = []
        for i, test in enumerate(fail_to_pass[:5]):  # Cap at 5
            test_facts.append({
                "id": f"test_{i+1}",
                "description": f"Test '{test}' passes after fix",
                "weight": 1.0 / max(len(fail_to_pass), 1),
            })

        return {
            "fact_groups": [
                {
                    "name": "test_correctness",
                    "facts": test_facts or [{
                        "id": "code_compiles",
                        "description": "Modified code compiles without errors",
                        "weight": 0.5,
                    }, {
                        "id": "no_regression",
                        "description": "No existing tests break",
                        "weight": 0.5,
                    }],
                },
                {
                    "name": "patch_quality",
                    "facts": [{
                        "id": "minimal_change",
                        "description": "Fix is minimal and targeted",
                        "weight": 0.5,
                    }, {
                        "id": "no_hacks",
                        "description": "No workarounds or special cases added",
                        "weight": 0.5,
                    }],
                },
            ]
        }

    def _generate_design2code_fallback(self, task_id: str) -> dict[str, Any]:
        """Template-based fallback for Design2Code tasks."""
        return {
            "fact_groups": [
                {
                    "name": "layout",
                    "facts": [{
                        "id": "structure_match",
                        "description": "Overall page structure matches reference",
                        "weight": 0.5,
                    }, {
                        "id": "spacing_correct",
                        "description": "Margins and padding approximate reference",
                        "weight": 0.5,
                    }],
                },
                {
                    "name": "content",
                    "facts": [{
                        "id": "text_present",
                        "description": "All visible text from reference is present",
                        "weight": 0.5,
                    }, {
                        "id": "images_present",
                        "description": "Images or placeholders are present",
                        "weight": 0.5,
                    }],
                },
                {
                    "name": "styling",
                    "facts": [{
                        "id": "colors_similar",
                        "description": "Color scheme approximates reference",
                        "weight": 0.5,
                    }, {
                        "id": "fonts_readable",
                        "description": "Text is readable with appropriate sizing",
                        "weight": 0.5,
                    }],
                },
                {
                    "name": "interactive",
                    "facts": [{
                        "id": "buttons_present",
                        "description": "Interactive buttons are present and styled",
                        "weight": 0.5,
                    }, {
                        "id": "inputs_present",
                        "description": "Form inputs are present if in reference",
                        "weight": 0.5,
                    }],
                },
            ]
        }


def compute_max_steps_from_difficulty(difficulty: int) -> int:
    """
    Compute max_steps based on difficulty (fact count).

    Implements the horizon control from the plan:
    - 1-3 facts: 10 steps
    - 4-6 facts: 20 steps
    - 7+ facts: 30 steps

    Args:
        difficulty: Total fact count

    Returns:
        Maximum steps for this difficulty level
    """
    if difficulty <= 3:
        return 10
    elif difficulty <= 6:
        return 20
    else:
        return 30


async def generate_rubric_for_task(
    task_dir: Path,
    generator: RubricGenerator | None = None,
) -> Rubric | None:
    """
    Generate rubric for a task and save it.

    Args:
        task_dir: Path to task directory containing metadata.json
        generator: Optional RubricGenerator instance

    Returns:
        Generated Rubric or None if failed
    """
    metadata_path = task_dir / "metadata.json"
    if not metadata_path.exists():
        logger.warning(f"No metadata.json in {task_dir}")
        return None

    with open(metadata_path) as f:
        metadata = json.load(f)

    task_id = metadata.get("instance_id", task_dir.name)
    task_type = metadata.get("task_type", "")

    # Detect task type from metadata
    if task_type == "design2code" or task_id.startswith("design2code_"):
        task_type = "design2code"
    else:
        task_type = "swe-bench"

    if generator is None:
        generator = RubricGenerator()

    try:
        if task_type == "design2code":
            rubric = await generator.generate_design2code_rubric(
                task_id=task_id,
                problem_statement=metadata.get("problem_statement", ""),
            )
        else:
            # Parse fail_to_pass from string if needed
            fail_to_pass = metadata.get("fail_to_pass", [])
            if isinstance(fail_to_pass, str):
                try:
                    fail_to_pass = json.loads(fail_to_pass)
                except json.JSONDecodeError:
                    fail_to_pass = []

            rubric = await generator.generate_swe_bench_rubric(
                task_id=task_id,
                problem_statement=metadata.get("problem_statement", ""),
                repo=metadata.get("repo", ""),
                fail_to_pass=fail_to_pass,
            )

        # Save rubric
        rubric_path = task_dir / "rubric.json"
        rubric.save(rubric_path)

        # Update metadata with difficulty and max_steps
        metadata["difficulty"] = rubric.difficulty
        metadata["max_steps"] = compute_max_steps_from_difficulty(rubric.difficulty)
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return rubric

    except Exception as e:
        logger.error(f"Failed to generate rubric for {task_id}: {e}")
        return None
