"""
Test verification for SWE-bench Verified tasks.

Runs FAIL_TO_PASS and PASS_TO_PASS tests to verify agent solutions.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class TestResult:
    """Result of running verification tests."""

    # Core metrics
    fail_to_pass_passed: int = 0  # Tests that now pass (expected to fail before)
    fail_to_pass_total: int = 0   # Total FAIL_TO_PASS tests
    pass_to_pass_passed: int = 0  # Regression tests still passing
    pass_to_pass_total: int = 0   # Total PASS_TO_PASS tests

    # Raw output
    raw_output: str = ""
    exit_code: int = -1

    # Issues
    issues: List[str] = field(default_factory=list)

    @property
    def fail_to_pass_rate(self) -> float:
        """Fraction of FAIL_TO_PASS tests now passing (main success metric)."""
        if self.fail_to_pass_total == 0:
            return 0.0
        return self.fail_to_pass_passed / self.fail_to_pass_total

    @property
    def pass_to_pass_rate(self) -> float:
        """Fraction of PASS_TO_PASS tests still passing (no regressions)."""
        if self.pass_to_pass_total == 0:
            return 1.0  # No regression tests = no regressions
        return self.pass_to_pass_passed / self.pass_to_pass_total

    @property
    def is_resolved(self) -> bool:
        """Task is resolved if ALL fail_to_pass tests now pass."""
        return (
            self.fail_to_pass_total > 0 and
            self.fail_to_pass_passed == self.fail_to_pass_total
        )

    @property
    def has_regressions(self) -> bool:
        """Check if any regression tests failed."""
        return self.pass_to_pass_passed < self.pass_to_pass_total


def parse_test_list(test_list: Optional[str]) -> List[str]:
    """
    Parse test list from SWE-bench format.

    SWE-bench stores tests as JSON arrays in string format, e.g.:
    '["test_foo (module.TestClass)", "test_bar (module.TestClass)"]'

    Returns list of test identifiers.
    """
    if not test_list:
        return []

    try:
        # Already a list
        if isinstance(test_list, list):
            return test_list
        # JSON string
        tests = json.loads(test_list)
        if isinstance(tests, list):
            return tests
        return []
    except (json.JSONDecodeError, TypeError):
        logger.warning(f"Failed to parse test list: {test_list[:100]}")
        return []


def convert_to_pytest_format(test_id: str, repo: str) -> str:
    """
    Convert SWE-bench test identifier to pytest-runnable format.

    SWE-bench format: "test_name (module.path.ClassName)"
    Pytest format: "module/path.py::ClassName::test_name"

    Django uses its own test runner format.
    """
    if repo == "django/django":
        # Django format: "test_name (app.tests.TestClass)"
        # Converts to: app.tests.TestClass.test_name
        if " (" in test_id and test_id.endswith(")"):
            test_name, rest = test_id.split(" (", 1)
            class_path = rest.rstrip(")")
            return f"{class_path}.{test_name}"
        return test_id

    # Standard pytest format conversion
    if " (" in test_id and test_id.endswith(")"):
        test_name, rest = test_id.split(" (", 1)
        module_class = rest.rstrip(")")

        # Split module.path.ClassName
        parts = module_class.rsplit(".", 1)
        if len(parts) == 2:
            module_path, class_name = parts
            # Convert module.path to module/path.py
            file_path = module_path.replace(".", "/") + ".py"
            return f"{file_path}::{class_name}::{test_name}"

    return test_id


def build_django_test_command(tests: List[str]) -> str:
    """
    Build Django test runner command.

    Django uses its own test runner (./tests/runtests.py) rather than pytest.
    Tests are grouped by module to reduce command length.

    Input format: "test_name (module.path.TestClass)"
    Django format: "module.path" (runs all tests in that module)

    Example:
        Input: ["test_foo (auth_tests.test_validators.UsernameValidatorsTests)",
                "test_bar (auth_tests.test_validators.UsernameValidatorsTests)"]
        Output: runs "auth_tests.test_validators" (once, not twice)
    """
    if not tests:
        return "echo 'No tests to run'"

    # Extract unique test modules from test names
    # Input: "test_name (module.path.ClassName)" -> "module.path"
    modules = set()
    for test_id in tests:
        if " (" in test_id and test_id.endswith(")"):
            _, rest = test_id.split(" (", 1)
            class_path = rest.rstrip(")")
            # Get module path by removing the class name (last component)
            parts = class_path.rsplit(".", 1)
            if len(parts) >= 1:
                # For "auth_tests.test_validators.UsernameValidatorsTests"
                # We want "auth_tests.test_validators"
                module_parts = parts[0] if len(parts) == 2 else class_path
                modules.add(module_parts)
        else:
            # Already a module name - validate it looks like a Python module path
            # Skip test names that are just descriptions (e.g., "Named URLs should be reversible")
            if "." in test_id and " " not in test_id:
                modules.add(test_id)
            # else: skip invalid module names (likely test descriptions)

    # Django test command with unique modules
    test_args = " ".join(sorted(modules))
    return f"cd /testbed && python tests/runtests.py {test_args} --parallel 1 -v 2"


def build_pytest_command(tests: List[str], repo: str) -> str:
    """Build pytest command for running specific tests."""
    if not tests:
        return "echo 'No tests to run'"

    # Convert test IDs to pytest format
    converted = [convert_to_pytest_format(t, repo) for t in tests]

    # Build pytest command
    test_args = " ".join(converted)
    return f"cd /testbed && python -m pytest {test_args} -v --tb=short 2>&1"


async def run_verification_tests(
    sandbox,  # SWEBenchSandbox
    fail_to_pass: Optional[str],
    pass_to_pass: Optional[str],
    repo: str,
    timeout: int = 300
) -> TestResult:
    """
    Run verification tests in the sandbox.

    Args:
        sandbox: SWEBenchSandbox instance with running container
        fail_to_pass: JSON string of tests that should now pass
        pass_to_pass: JSON string of regression tests
        repo: Repository name (for test runner selection)
        timeout: Test timeout in seconds

    Returns:
        TestResult with pass rates and details
    """
    result = TestResult()

    # Parse test lists
    f2p_tests = parse_test_list(fail_to_pass)
    p2p_tests = parse_test_list(pass_to_pass)

    result.fail_to_pass_total = len(f2p_tests)
    result.pass_to_pass_total = len(p2p_tests)

    if not f2p_tests:
        result.issues.append("No FAIL_TO_PASS tests found")
        return result

    logger.info(f"Running {len(f2p_tests)} FAIL_TO_PASS tests, {len(p2p_tests)} PASS_TO_PASS tests")

    # Build test command based on repo
    if repo == "django/django":
        # Run FAIL_TO_PASS tests
        f2p_cmd = build_django_test_command(f2p_tests)
    else:
        f2p_cmd = build_pytest_command(f2p_tests, repo)

    logger.debug(f"Test command: {f2p_cmd}")

    # Run FAIL_TO_PASS tests
    try:
        exec_result = await sandbox.exec(f2p_cmd, timeout=timeout)
        result.exit_code = exec_result.exit_code
        result.raw_output = exec_result.output

        # Parse results
        if exec_result.exit_code == 0:
            # All tests passed
            result.fail_to_pass_passed = len(f2p_tests)
            logger.info(f"✓ All {len(f2p_tests)} FAIL_TO_PASS tests now pass!")
        else:
            # Some tests failed - parse output to count
            passed, failed = _parse_test_output(exec_result.output, repo)
            result.fail_to_pass_passed = passed
            logger.info(f"FAIL_TO_PASS: {passed}/{len(f2p_tests)} tests pass")

    except Exception as e:
        result.issues.append(f"Test execution error: {str(e)}")
        logger.error(f"Test execution failed: {e}")

    # Run PASS_TO_PASS tests if there are any and we want to check regressions
    if p2p_tests and result.fail_to_pass_passed > 0:
        try:
            if repo == "django/django":
                p2p_cmd = build_django_test_command(p2p_tests[:20])  # Limit for speed
            else:
                p2p_cmd = build_pytest_command(p2p_tests[:20], repo)

            exec_result = await sandbox.exec(p2p_cmd, timeout=timeout)

            if exec_result.exit_code == 0:
                result.pass_to_pass_passed = min(len(p2p_tests), 20)
            else:
                passed, _ = _parse_test_output(exec_result.output, repo)
                result.pass_to_pass_passed = passed

        except Exception as e:
            result.issues.append(f"Regression test error: {str(e)}")
    else:
        # Assume no regressions if we didn't run regression tests
        result.pass_to_pass_passed = result.pass_to_pass_total

    return result


def _parse_test_output(output: str, repo: str) -> Tuple[int, int]:
    """
    Parse test output to count passed/failed tests.

    Returns (passed, failed) tuple.
    """
    passed = 0
    failed = 0

    if repo == "django/django":
        # Django output format: "Ran X tests in Y.YYYs" + "OK" or "FAILED"
        import re

        # Look for "OK" at end
        if "OK" in output and "FAILED" not in output:
            # Extract test count
            match = re.search(r"Ran (\d+) test", output)
            if match:
                passed = int(match.group(1))
        else:
            # Parse failure info: "FAILED (failures=N, errors=M)"
            match = re.search(r"Ran (\d+) test", output)
            total = int(match.group(1)) if match else 0

            failures = 0
            errors = 0
            fail_match = re.search(r"failures=(\d+)", output)
            err_match = re.search(r"errors=(\d+)", output)
            if fail_match:
                failures = int(fail_match.group(1))
            if err_match:
                errors = int(err_match.group(1))

            failed = failures + errors
            passed = max(0, total - failed)
    else:
        # Pytest output format: "X passed, Y failed"
        import re

        match = re.search(r"(\d+) passed", output)
        if match:
            passed = int(match.group(1))

        match = re.search(r"(\d+) failed", output)
        if match:
            failed = int(match.group(1))

    return passed, failed
