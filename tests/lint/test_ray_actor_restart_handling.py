"""
Lint: Code using Ray actors must handle actor restarts gracefully.

Mistakes this prevents:
- Epoch mismatch errors when Ray restarts an actor (max_restarts > 0)
- Step ID validation failures after actor recovery
- Stale actor handles causing silent failures

Rule: External interfaces that wrap Ray actors with max_restarts > 0 must
catch and handle epoch/step mismatch errors by re-initializing state.

Background:
When a Ray actor has max_restarts=3 and crashes, Ray creates a new actor
instance with fresh state (epoch=0). If the caller still holds epoch=1
from before the crash, the next call will fail with "Epoch mismatch".
This is a correctness feature, but callers must handle it gracefully.
"""

import ast
import re
from pathlib import Path

import pytest


def find_ray_actors_with_restarts() -> list[tuple[Path, str, int]]:
    """Find Ray actor classes that have max_restarts > 0."""
    project_root = Path(__file__).parent.parent.parent
    w8_rl = project_root / "w8_rl"

    actors = []

    for filepath in w8_rl.rglob("*.py"):
        source = filepath.read_text()

        # Look for @ray.remote decorators with max_restarts
        pattern = r"@ray\.remote\([^)]*max_restarts\s*=\s*(\d+)"
        for match in re.finditer(pattern, source):
            max_restarts = int(match.group(1))
            if max_restarts > 0:
                # Find the class name
                after_decorator = source[match.end() :]
                class_match = re.search(r"class\s+(\w+)", after_decorator)
                if class_match:
                    actors.append((filepath, class_match.group(1), max_restarts))

    return actors


def find_actor_wrappers(actor_class: str) -> list[tuple[Path, str]]:
    """Find classes that wrap a given actor class."""
    project_root = Path(__file__).parent.parent.parent
    w8_rl = project_root / "w8_rl"

    wrappers = []

    for filepath in w8_rl.rglob("*.py"):
        source = filepath.read_text()

        # Look for classes that reference the actor
        if actor_class in source:
            # Find class definitions in this file
            for match in re.finditer(r"class\s+(\w+)", source):
                class_name = match.group(1)
                # Check if this class creates or uses the actor
                class_start = match.end()
                next_class = re.search(r"\nclass\s+", source[class_start:])
                if next_class:
                    class_body = source[class_start : class_start + next_class.start()]
                else:
                    class_body = source[class_start:]

                if actor_class in class_body:
                    wrappers.append((filepath, class_name))

    return wrappers


def check_epoch_mismatch_handling(filepath: Path, class_name: str) -> list[str]:
    """Check if a wrapper class handles epoch mismatch errors."""
    source = filepath.read_text()

    # Find the class body
    class_match = re.search(rf"class\s+{class_name}", source)
    if not class_match:
        return []

    class_start = class_match.end()
    next_class = re.search(r"\nclass\s+", source[class_start:])
    if next_class:
        class_body = source[class_start : class_start + next_class.start()]
    else:
        class_body = source[class_start:]

    violations = []

    # Check if class calls step_external or similar methods
    calls_external = any(
        method in class_body
        for method in ["step_external", "reset_external", "close_external"]
    )

    if not calls_external:
        return []

    # Check for epoch mismatch handling patterns
    handles_mismatch = any(
        pattern in class_body
        for pattern in [
            "Epoch mismatch",
            "epoch mismatch",
            "Step ID mismatch",
            "step_id mismatch",
            "re-initializing",
            "reinitialize",
            "reset_external",  # In except block
        ]
    )

    # Check for try/except around step_external
    has_try_except = "try:" in class_body and "except" in class_body

    if not handles_mismatch:
        violations.append(
            f"{filepath.relative_to(Path.cwd())} class {class_name}:\n"
            f"  Calls step_external but doesn't handle epoch mismatch.\n"
            f"  Ray actors with max_restarts>0 can restart with epoch=0.\n"
            f"  Fix: Catch ValueError('Epoch mismatch') and re-initialize."
        )

    return violations


class TestRayActorRestartHandling:
    """Ensure code handles Ray actor restarts gracefully."""

    def test_actors_with_restarts_are_documented(self):
        """Ray actors with max_restarts should document restart behavior."""
        actors = find_ray_actors_with_restarts()

        if not actors:
            pytest.skip("No Ray actors with max_restarts found")

        for filepath, class_name, max_restarts in actors:
            source = filepath.read_text()

            # Check for documentation about restarts
            has_restart_docs = any(
                term in source
                for term in [
                    "max_restarts",
                    "actor restart",
                    "epoch mismatch",
                    "fresh state",
                ]
            )

            if not has_restart_docs:
                pytest.fail(
                    f"{filepath.relative_to(Path.cwd())} class {class_name}:\n"
                    f"  Has max_restarts={max_restarts} but no restart documentation.\n"
                    f"  Document that callers must handle epoch mismatch after restart."
                )

    def test_wrappers_handle_epoch_mismatch(self):
        """Classes wrapping Ray actors must handle epoch mismatch errors."""
        actors = find_ray_actors_with_restarts()

        if not actors:
            pytest.skip("No Ray actors with max_restarts found")

        all_violations = []

        for _, actor_class, _ in actors:
            wrappers = find_actor_wrappers(actor_class)
            for filepath, wrapper_class in wrappers:
                violations = check_epoch_mismatch_handling(filepath, wrapper_class)
                all_violations.extend(violations)

        if all_violations:
            pytest.fail(
                f"Found {len(all_violations)} wrappers missing epoch mismatch handling:\n\n"
                + "\n\n".join(all_violations)
            )

    def test_external_api_has_epoch_validation(self):
        """The external API (step_external) must validate epoch/step_id."""
        project_root = Path(__file__).parent.parent.parent
        env_actor = project_root / "w8_rl" / "rollout" / "env_actor.py"

        if not env_actor.exists():
            pytest.skip("env_actor.py not found")

        source = env_actor.read_text()

        # Check step_external has epoch validation
        step_external_match = re.search(
            r"async def step_external\([^)]+\).*?(?=\n    async def |\nclass |\Z)",
            source,
            re.DOTALL,
        )

        if not step_external_match:
            pytest.fail("step_external method not found in env_actor.py")

        method_body = step_external_match.group()

        # Must validate epoch
        if "epoch" not in method_body or "!=" not in method_body:
            pytest.fail(
                "step_external must validate epoch parameter:\n"
                "  if epoch != self.epoch: raise ValueError('Epoch mismatch')"
            )

        # Must validate step_id
        if "step_id" not in method_body:
            pytest.fail(
                "step_external must validate step_id parameter:\n"
                "  if step_id != self.step_id: raise ValueError('Step ID mismatch')"
            )
