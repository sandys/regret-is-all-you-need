"""
Lint: Quality comparison tests must use complex images, not solid colors.

WebP (and other lossy formats) compress solid-color images nearly identically
regardless of quality setting. Tests that verify quality affects file size
must use noisy/complex images to be reliable.

This lint detects:
- Tests with "quality" in the name that use create_test_image with color=

Note: Tests comparing different formats (PNG vs WebP) work fine with solid colors
because the formats compress differently. This lint only flags tests comparing
quality levels within the same format.

References:
- tests/rollout/test_screenshot.py:test_webp_quality_affects_size was flaky
  because solid green image compressed to same size at quality=20 and quality=95
"""

import ast
import re
from pathlib import Path

import pytest


def find_test_files() -> list[Path]:
    """Find all test files that might have compression tests."""
    tests_dir = Path("tests")
    return list(tests_dir.rglob("test_*.py"))


def extract_test_functions_with_solid_color_images(filepath: Path) -> list[str]:
    """
    Find test functions that:
    1. Have 'quality' in their name (case-insensitive) - tests comparing different quality settings
    2. Call create_test_image with a color= argument

    Note: We only flag tests with 'quality' in the name, not 'compress'.
    Tests comparing PNG vs WebP (compression ratio tests) work fine with solid colors
    because PNG and WebP compress differently. The issue is only with tests comparing
    different quality levels of the SAME format, where solid colors produce identical sizes.

    Returns list of function names that violate the rule.
    """
    violations = []

    try:
        source = filepath.read_text()
        tree = ast.parse(source)
    except Exception:
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            func_name = node.name
            # Only flag tests comparing quality levels (not format comparisons)
            # "compress" tests (PNG vs WebP) work fine with solid colors
            if not re.search(r"quality", func_name, re.IGNORECASE):
                continue

            # Check function body for create_test_image with color=
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    # Check if it's a call to create_test_image
                    func = child.func
                    if isinstance(func, ast.Name) and func.id == "create_test_image":
                        # Check for color= keyword argument
                        for keyword in child.keywords:
                            if keyword.arg == "color":
                                violations.append(func_name)
                                break

    return violations


class TestCompressionTestImages:
    """Lint tests for compression test image quality."""

    def test_no_solid_color_images_in_compression_tests(self):
        """
        Compression/quality tests must not use solid-color images.

        Solid colors compress nearly identically regardless of quality setting,
        making tests flaky or always-pass. Use noisy/complex images instead.

        If this test fails:
        1. Find the test function mentioned in the error
        2. Replace create_test_image(color="...") with create_noisy_image()
        3. See tests/rollout/test_screenshot.py for example of create_noisy_image()
        """
        all_violations = []

        for filepath in find_test_files():
            violations = extract_test_functions_with_solid_color_images(filepath)
            for func_name in violations:
                all_violations.append(f"{filepath}::{func_name}")

        if all_violations:
            pytest.fail(
                f"Found {len(all_violations)} compression test(s) using solid-color images:\n"
                + "\n".join(f"  - {v}" for v in all_violations)
                + "\n\nUse create_noisy_image() instead of create_test_image(color=...) "
                + "for compression/quality tests."
            )

    def test_lint_detects_known_pattern(self):
        """Verify the lint logic works on a known bad pattern."""
        bad_code = '''
def test_webp_quality_affects_size():
    img = create_test_image(640, 480, color="green")
    # test compression
'''
        tree = ast.parse(bad_code)
        # Should detect the violation
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and "quality" in node.name:
                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        func = child.func
                        if isinstance(func, ast.Name) and func.id == "create_test_image":
                            has_color = any(k.arg == "color" for k in child.keywords)
                            assert has_color, "Lint should detect color= in create_test_image"
                            return
        pytest.fail("Lint should have found the violation in test code")

    def test_lint_allows_noisy_images(self):
        """Verify the lint does not flag create_noisy_image()."""
        good_code = '''
def test_webp_quality_affects_size():
    img = create_noisy_image(640, 480)
    # test compression
'''
        tree = ast.parse(good_code)
        # Should NOT detect any violation
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and "quality" in node.name:
                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        func = child.func
                        if isinstance(func, ast.Name) and func.id == "create_test_image":
                            pytest.fail("Lint incorrectly flagged create_noisy_image usage")
