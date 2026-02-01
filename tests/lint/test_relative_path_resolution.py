"""
Lint: Code must resolve relative paths against appropriate base directories.

Mistakes this prevents:
- Using relative paths from metadata without resolving against task_dir
- Assuming current working directory is the task directory
- File not found errors when relative paths are used from different cwd

Rule: When reading paths from task metadata, if the path is relative,
resolve it against the task directory (_task_dir or task_dir key).
"""

import ast
import re
from pathlib import Path

import pytest


def find_files_reading_task_metadata() -> list[Path]:
    """Find Python files that read task metadata paths."""
    project_root = Path(__file__).parent.parent.parent
    w8_rl = project_root / "w8_rl"

    relevant_files = []
    path_keys = ["reference_image", "reference_image_path", "reference_html"]

    for filepath in w8_rl.rglob("*.py"):
        source = filepath.read_text()

        # Check if file accesses path keys from payloads
        if any(f'get("{key}")' in source or f"['{key}']" in source for key in path_keys):
            relevant_files.append(filepath)

    return relevant_files


def check_relative_path_handling(filepath: Path) -> list[str]:
    """Check if file handles relative paths properly."""
    source = filepath.read_text()
    violations = []

    # Patterns that indicate path reading without resolution
    # Look for: path = payload.get("reference_image")
    # Without subsequent: if not path.is_absolute(): path = task_dir / path

    path_keys = ["reference_image", "reference_image_path", "reference_html"]

    # Skip files that:
    # - Are type definitions or tests
    # - Receive paths from task loading (which already resolves them)
    # - Are downstream consumers that trust the path source
    skip_patterns = [
        "/types.py",
        "/test_",
        "/renderer.py",     # Receives paths from task loading
        "/evaluator.py",    # Receives paths from instance dict (different flow)
    ]
    if any(pattern in str(filepath) for pattern in skip_patterns):
        return []

    for key in path_keys:
        # Find .get("key") calls
        pattern = rf'\.get\(["\']({key})["\']'
        matches = list(re.finditer(pattern, source))

        if not matches:
            continue

        for match in matches:
            # Get surrounding context (next 20 lines for better detection)
            pos = match.end()
            lines_after = source[pos:].split("\n")[:20]
            context = "\n".join(lines_after)

            # Check for relative path resolution patterns
            has_resolution = any(
                pattern in context
                for pattern in [
                    "is_absolute",
                    "Path(",
                    "/ ",  # Path division
                    "task_dir",
                    "_task_dir",
                    "resolve(",
                    # Fallback pattern (checking another key)
                    "or self.current_task_payload.get",
                ]
            )

            # Also check if this is part of a fallback chain
            line_start = source.rfind("\n", 0, match.start()) + 1
            line = source[line_start : source.find("\n", match.end())]
            is_fallback_chain = " or " in line or ".get(" in line[:line.find(key)]

            if not has_resolution and not is_fallback_chain:
                # Find line number
                line_num = source[:match.start()].count("\n") + 1
                violations.append(
                    f"{filepath.relative_to(Path.cwd())}:{line_num}\n"
                    f"  Reads '{key}' without checking if path is relative.\n"
                    f"  If relative, must resolve against task_dir.\n"
                    f"  Example:\n"
                    f"    path = Path(value)\n"
                    f"    if not path.is_absolute():\n"
                    f"        path = Path(task_dir) / value"
                )
                break  # One violation per file per key

    return violations


class TestRelativePathResolution:
    """Ensure code resolves relative paths correctly."""

    def test_path_keys_are_resolved(self):
        """Code reading path keys must handle relative paths."""
        files = find_files_reading_task_metadata()

        if not files:
            pytest.skip("No files reading task metadata found")

        all_violations = []
        for filepath in files:
            violations = check_relative_path_handling(filepath)
            all_violations.extend(violations)

        if all_violations:
            pytest.fail(
                f"Found {len(all_violations)} missing relative path resolutions:\n\n"
                + "\n\n".join(all_violations)
            )

    def test_task_dir_is_available(self):
        """
        When loading tasks, _task_dir should be added to metadata.

        This ensures relative paths can be resolved later.
        """
        project_root = Path(__file__).parent.parent.parent

        # Check task loading code
        train_tinker = project_root / "scripts" / "train_tinker.py"
        if not train_tinker.exists():
            pytest.skip("train_tinker.py not found")

        source = train_tinker.read_text()

        # Should add _task_dir to metadata
        if "_task_dir" not in source and "task_dir" not in source:
            pytest.fail(
                "train_tinker.py should add _task_dir to task metadata\n"
                "  This allows relative paths to be resolved against task directory"
            )

        # Check it's actually added during task loading
        if "load_tasks" in source:
            load_tasks_match = re.search(
                r"def load_tasks\([^)]+\).*?(?=\ndef |\Z)", source, re.DOTALL
            )
            if load_tasks_match:
                func_body = load_tasks_match.group()
                if '_task_dir' not in func_body and 'task_dir' not in func_body:
                    pytest.fail(
                        "load_tasks() should add _task_dir to each task metadata\n"
                        "  Example: metadata['_task_dir'] = str(subdir)"
                    )

    def test_env_actor_resolves_relative_paths(self):
        """env_actor.py must resolve relative reference_image paths."""
        project_root = Path(__file__).parent.parent.parent
        env_actor = project_root / "w8_rl" / "rollout" / "env_actor.py"

        if not env_actor.exists():
            pytest.skip("env_actor.py not found")

        source = env_actor.read_text()

        # Should handle relative paths
        has_relative_handling = any(
            pattern in source
            for pattern in [
                "is_absolute()",
                "if not ref_path.is_absolute",
                "_task_dir",
            ]
        )

        if not has_relative_handling:
            pytest.fail(
                "env_actor.py should resolve relative reference_image paths.\n"
                "  When reference_image_path='reference.png', resolve against task_dir"
            )
