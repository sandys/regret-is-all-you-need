"""
Lint: Code must handle key name variations consistently.

Mistakes this prevents:
- Code looking for "reference_image" when files have "reference_image_path"
- Assuming a single key name when multiple variations exist in the codebase
- Silent failures when expected keys are missing

Rule: Code that reads task payloads must check all known variations of a key,
or the codebase must standardize on a single key name.
"""

import ast
import re
from pathlib import Path

import pytest

# Known key variations that should be handled together
KEY_VARIATIONS = {
    "reference_image": ["reference_image", "reference_image_path"],
    "reference_html": ["reference_html", "reference_html_path"],
    "task_dir": ["task_dir", "_task_dir", "task_directory"],
    "instance_id": ["instance_id", "task_id"],
}


def find_python_files() -> list[Path]:
    """Find all Python files in w8_rl."""
    project_root = Path(__file__).parent.parent.parent
    w8_rl = project_root / "w8_rl"
    return list(w8_rl.rglob("*.py"))


def extract_dict_get_calls(source: str) -> list[tuple[str, int]]:
    """
    Extract all .get("key") calls from source code.

    Returns list of (key, line_number) tuples.
    """
    results = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return results

    for node in ast.walk(tree):
        # Look for method calls like payload.get("key")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "get" and node.args:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        results.append((arg.value, node.lineno))

    return results


def check_key_usage_in_file(filepath: Path, source: str) -> list[str]:
    """Check if file handles key variations properly."""
    violations = []

    # Skip files that are just type definitions, specs, or tests
    skip_patterns = ["/types.py", "/spec.py", "/test_", "renderer.py"]
    if any(pattern in str(filepath) for pattern in skip_patterns):
        return []

    get_calls = extract_dict_get_calls(source)
    keys_used = {key for key, _ in get_calls}

    for primary_key, variations in KEY_VARIATIONS.items():
        # Check if file uses any of the variations
        used_variations = keys_used & set(variations)

        if not used_variations:
            continue

        # If using a key, should handle fallback to other variations
        # Check if the code has OR logic for fallbacks
        missing_fallbacks = set(variations) - used_variations

        if missing_fallbacks and len(used_variations) == 1:
            # Only warn if it's a payload access that might need fallback
            used_key = list(used_variations)[0]
            for key, line in get_calls:
                if key == used_key:
                    # Check surrounding context for fallback pattern
                    lines = source.split("\n")
                    context_start = max(0, line - 5)
                    context_end = min(len(lines), line + 5)
                    context = "\n".join(lines[context_start:context_end])

                    # Check for common fallback patterns
                    has_fallback = (
                        " or " in context
                        or "if not " in context
                        or f'"{list(missing_fallbacks)[0]}"' in context
                        # Also check for nearby usage of the other key
                        or any(fb in context for fb in missing_fallbacks)
                    )

                    if not has_fallback:
                        violations.append(
                            f"{filepath.relative_to(Path.cwd())}:{line}\n"
                            f"  Uses '{used_key}' without fallback to {missing_fallbacks}\n"
                            f"  Consider: payload.get('{used_key}') or payload.get('{list(missing_fallbacks)[0]}')"
                        )
                    break  # Only report once per file

    return violations


class TestKeyConsistency:
    """Ensure code handles key name variations consistently."""

    def test_reference_image_key_handling(self):
        """Code accessing reference_image should handle _path suffix variation."""
        python_files = find_python_files()
        violations = []

        for filepath in python_files:
            source = filepath.read_text()

            # Skip if file doesn't deal with reference images
            if "reference_image" not in source:
                continue

            file_violations = check_key_usage_in_file(filepath, source)
            violations.extend(file_violations)

        # Filter to only reference_image violations
        ref_violations = [v for v in violations if "reference_image" in v]

        if ref_violations:
            pytest.fail(
                f"Found {len(ref_violations)} potential key consistency issues:\n\n"
                + "\n\n".join(ref_violations[:5])  # Limit output
                + ("\n\n..." if len(ref_violations) > 5 else "")
            )

    def test_no_magic_string_keys_without_constants(self):
        """
        Important payload keys should be defined as constants.

        This prevents typos and makes key variations explicit.
        """
        project_root = Path(__file__).parent.parent.parent

        # Check for a constants file or key definitions
        constants_patterns = [
            project_root / "w8_rl" / "constants.py",
            project_root / "w8_rl" / "keys.py",
            project_root / "w8_rl" / "tasks" / "keys.py",
        ]

        # For now, just verify the env_actor handles both keys
        env_actor = project_root / "w8_rl" / "rollout" / "env_actor.py"
        if env_actor.exists():
            source = env_actor.read_text()

            # Check that it handles both reference_image variations
            handles_both = (
                'get("reference_image")' in source
                and 'get("reference_image_path")' in source
            )

            if not handles_both:
                pytest.fail(
                    "env_actor.py should handle both 'reference_image' and "
                    "'reference_image_path' keys for backward compatibility"
                )
