"""
Lint: Task metadata must be portable (no hardcoded container paths).

Mistakes this prevents:
- Hardcoded paths like /home/ray/app/benchmarks/... that break when tasks
  are mounted at different locations
- Absolute paths that assume a specific container directory structure
- Paths that work locally but fail in containers

Rule: All paths in metadata.json should be relative to the task directory.
"""

import json
import re
from pathlib import Path

import pytest

# Patterns that indicate hardcoded container paths
FORBIDDEN_PATH_PATTERNS = [
    r"^/home/ray/",           # Ray container home
    r"^/app/",                # Generic container app dir
    r"^/data/",               # Container data mount (should be relative)
    r"^/mnt/",                # Mount points (should be relative)
    r"^/tmp/",                # Temp paths (ephemeral)
    r"^C:\\",                 # Windows absolute paths
    r"^/Users/",              # macOS home directories
    r"^/home/[^/]+/Code/",    # Developer workstations
]

# Keys that typically contain paths
PATH_KEYS = [
    "reference_image_path",
    "reference_html_path",
    "reference_image",
    "reference_html",
    "task_dir",
    "patch_path",
    "test_path",
    "dockerfile_path",
]


def find_all_metadata_files() -> list[Path]:
    """Find all metadata.json files in task directories."""
    project_root = Path(__file__).parent.parent.parent

    metadata_files = []

    # Check w8_storage (new location)
    w8_storage = project_root / "w8_storage"
    if w8_storage.exists():
        metadata_files.extend(w8_storage.rglob("*/tasks/*/metadata.json"))

    # Check tasks (legacy location)
    tasks_dir = project_root / "tasks"
    if tasks_dir.exists():
        metadata_files.extend(tasks_dir.rglob("*/metadata.json"))

    return metadata_files


def is_forbidden_path(path: str) -> tuple[bool, str]:
    """Check if a path matches any forbidden pattern."""
    for pattern in FORBIDDEN_PATH_PATTERNS:
        if re.match(pattern, path):
            return True, pattern
    return False, ""


def is_relative_path(path: str) -> bool:
    """Check if a path is relative (portable)."""
    if not path:
        return True
    # Relative paths don't start with /
    return not path.startswith("/") and not re.match(r"^[A-Za-z]:\\", path)


class TestTaskMetadataPortability:
    """Ensure task metadata uses portable, relative paths."""

    def test_no_hardcoded_container_paths(self):
        """Metadata files must not contain hardcoded container paths."""
        metadata_files = find_all_metadata_files()

        if not metadata_files:
            pytest.skip("No metadata files found")

        violations = []

        for metadata_file in metadata_files:
            try:
                with open(metadata_file) as f:
                    metadata = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                violations.append(f"{metadata_file}: Failed to parse: {e}")
                continue

            for key in PATH_KEYS:
                if key not in metadata:
                    continue

                value = metadata[key]
                if not isinstance(value, str) or not value:
                    continue

                is_forbidden, pattern = is_forbidden_path(value)
                if is_forbidden:
                    violations.append(
                        f"{metadata_file.relative_to(Path.cwd())}:\n"
                        f"  Key '{key}' has hardcoded path: {value}\n"
                        f"  Matches forbidden pattern: {pattern}\n"
                        f"  Fix: Use relative path like 'reference.png'"
                    )

        if violations:
            pytest.fail(
                f"Found {len(violations)} hardcoded container paths:\n\n"
                + "\n\n".join(violations)
            )

    def test_path_keys_are_relative(self):
        """All path keys should use relative paths for portability."""
        metadata_files = find_all_metadata_files()

        if not metadata_files:
            pytest.skip("No metadata files found")

        violations = []

        for metadata_file in metadata_files:
            try:
                with open(metadata_file) as f:
                    metadata = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue

            for key in PATH_KEYS:
                if key not in metadata:
                    continue

                value = metadata[key]
                if not isinstance(value, str) or not value:
                    continue

                if not is_relative_path(value):
                    violations.append(
                        f"{metadata_file.relative_to(Path.cwd())}:\n"
                        f"  Key '{key}' should be relative: {value}"
                    )

        if violations:
            pytest.fail(
                f"Found {len(violations)} non-relative paths:\n\n"
                + "\n\n".join(violations)
            )

    def test_referenced_files_exist(self):
        """Files referenced in metadata should exist in task directory."""
        metadata_files = find_all_metadata_files()

        if not metadata_files:
            pytest.skip("No metadata files found")

        violations = []

        for metadata_file in metadata_files:
            task_dir = metadata_file.parent

            try:
                with open(metadata_file) as f:
                    metadata = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue

            # Check relative path references
            for key in ["reference_image_path", "reference_image"]:
                if key not in metadata:
                    continue

                value = metadata[key]
                if not isinstance(value, str) or not value:
                    continue

                # Only check relative paths
                if is_relative_path(value):
                    ref_path = task_dir / value
                    if not ref_path.exists():
                        violations.append(
                            f"{metadata_file.relative_to(Path.cwd())}:\n"
                            f"  Key '{key}' references non-existent file: {value}\n"
                            f"  Expected at: {ref_path}"
                        )

        if violations:
            pytest.fail(
                f"Found {len(violations)} missing referenced files:\n\n"
                + "\n\n".join(violations)
            )
