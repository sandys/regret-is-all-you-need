"""
Lint: Scripts must be path-agnostic (no hardcoded directory structures).

Mistakes this prevents:
- Scripts assuming tasks are in benchmarks/<name>/ structure
- Hardcoded container mount paths that break with different mounts
- Scripts that can't accept arbitrary external paths

Rule: Scripts should accept all paths as arguments and not assume
any particular directory structure.
"""

import re
from pathlib import Path

import pytest


def find_shell_scripts() -> list[Path]:
    """Find all shell scripts in scripts/ directory."""
    project_root = Path(__file__).parent.parent.parent
    scripts_dir = project_root / "scripts"
    return list(scripts_dir.glob("*.sh"))


def check_hardcoded_structures(filepath: Path) -> list[str]:
    """Check for hardcoded directory structure assumptions."""
    source = filepath.read_text()
    violations = []

    # Patterns that indicate hardcoded structure assumptions
    problematic_patterns = [
        # Deriving paths from benchmark name
        (
            r'\$\{?[A-Z_]+\}/benchmarks/\$',
            "Derives benchmark path from name - should accept --task-dir directly",
        ),
        (
            r'benchmarks/\$\{?BENCHMARK',
            "Hardcodes benchmarks/ prefix - should accept full path",
        ),
        # Assuming policy.json location
        (
            r'\$BENCHMARK_DIR/policy\.json',
            "Assumes policy.json in benchmark dir - should accept --policy-config",
        ),
        # Assuming tasks/ subdirectory
        (
            r'\$BENCHMARK_DIR/tasks"?\s*$',
            "Assumes tasks/ subdirectory - should accept --task-dir directly",
        ),
        # Hardcoded container paths without variable
        (
            r'"/home/ray/app/benchmarks/',
            "Hardcoded container path - should use variable mount point",
        ),
    ]

    lines = source.split("\n")
    for i, line in enumerate(lines, 1):
        # Skip comments
        if line.strip().startswith("#"):
            continue

        for pattern, message in problematic_patterns:
            if re.search(pattern, line):
                violations.append(
                    f"{filepath.name}:{i}: {message}\n"
                    f"  Line: {line.strip()}"
                )

    return violations


def check_accepts_arbitrary_paths(filepath: Path) -> list[str]:
    """Check that script accepts arbitrary paths as arguments."""
    source = filepath.read_text()
    violations = []

    # Skip legacy scripts that will be deprecated
    legacy_scripts = ["train_swebench.sh", "train_swebench_tinker.sh", "train_design2code.sh"]
    if filepath.name in legacy_scripts:
        return []

    # Should have --task-dir argument
    if "task-dir" not in source and "TASK_DIR" not in source:
        violations.append(
            f"{filepath.name}: Missing --task-dir argument\n"
            f"  Scripts should accept arbitrary task directory paths"
        )

    # Should support direct path specification (not just shortcuts)
    has_direct_path = any(
        pattern in source
        for pattern in ["--task-dir)", "--task-dir=", 'TASK_DIR="$2"']
    )

    has_shortcut_only = "@*)" in source and not has_direct_path

    if has_shortcut_only:
        violations.append(
            f"{filepath.name}: Only supports @shortcuts, not direct paths\n"
            f"  Should also accept: --task-dir /path/to/tasks"
        )

    return violations


class TestPathAgnosticScripts:
    """Ensure scripts are path-agnostic and accept arbitrary paths."""

    def test_no_hardcoded_directory_structures(self):
        """Scripts should not assume specific directory structures."""
        scripts = find_shell_scripts()

        if not scripts:
            pytest.skip("No shell scripts found")

        # Focus on training scripts
        training_scripts = [s for s in scripts if "train" in s.name]

        all_violations = []
        for script in training_scripts:
            violations = check_hardcoded_structures(script)
            all_violations.extend(violations)

        if all_violations:
            pytest.fail(
                f"Found {len(all_violations)} hardcoded structure assumptions:\n\n"
                + "\n\n".join(all_violations)
            )

    def test_scripts_accept_arbitrary_paths(self):
        """Training scripts should accept arbitrary task directory paths."""
        scripts = find_shell_scripts()

        if not scripts:
            pytest.skip("No shell scripts found")

        training_scripts = [s for s in scripts if "train" in s.name]

        all_violations = []
        for script in training_scripts:
            violations = check_accepts_arbitrary_paths(script)
            all_violations.extend(violations)

        if all_violations:
            pytest.fail(
                f"Found {len(all_violations)} scripts not accepting arbitrary paths:\n\n"
                + "\n\n".join(all_violations)
            )

    def test_docker_mounts_are_configurable(self):
        """Docker volume mounts should not be hardcoded."""
        scripts = find_shell_scripts()

        if not scripts:
            pytest.skip("No shell scripts found")

        for script in scripts:
            source = script.read_text()

            # Check for docker run/compose with -v
            if "-v " not in source and "--volume" not in source:
                continue

            # Hardcoded mount patterns
            hardcoded_mounts = [
                r'-v\s+["\']?/[^$][^:]+:/home/ray/app/benchmarks',
                r'-v\s+["\']?\./benchmarks:/home/ray/app/benchmarks',
            ]

            for pattern in hardcoded_mounts:
                if re.search(pattern, source):
                    pytest.fail(
                        f"{script.name}: Hardcoded volume mount\n"
                        f"  Pattern: {pattern}\n"
                        f"  Fix: Use variables like -v ${{TASK_DIR}}:/data/tasks"
                    )

    def test_help_shows_path_options(self):
        """Script help should document path options clearly."""
        scripts = find_shell_scripts()

        if not scripts:
            pytest.skip("No shell scripts found")

        # Skip legacy scripts
        legacy_scripts = ["train_swebench.sh", "train_swebench_tinker.sh", "train_design2code.sh"]
        training_scripts = [
            s for s in scripts
            if "train" in s.name and s.name not in legacy_scripts
        ]

        for script in training_scripts:
            source = script.read_text()

            # Should have help function or usage
            has_help = "show_help" in source or "Usage:" in source or "--help" in source

            if not has_help:
                pytest.fail(
                    f"{script.name}: Missing help/usage documentation\n"
                    f"  Users need to know how to specify custom paths"
                )

            # Help should mention --task-dir
            if has_help and "--task-dir" not in source:
                pytest.fail(
                    f"{script.name}: Help doesn't document --task-dir option\n"
                    f"  Users need to know they can use custom task directories"
                )
