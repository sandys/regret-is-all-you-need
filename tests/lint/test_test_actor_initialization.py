"""
Lint rules for test actor initialization.

These rules prevent bugs where test actors are created without proper initialization,
leading to hanging tests or AttributeError on None fields.

Bugs caught:
- action_queue is None: EnvActorBase.action_queue is initialized in async _run(),
  but tests that call receive_action() need it initialized manually.
- start_episode hangs: EnvActorBase.start_episode() calls CDP operations that
  hang without a mock or real connection.
"""

import ast
import re
from pathlib import Path


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _load_ast(path: str) -> ast.AST:
    return ast.parse(_read(path), filename=path)


# =============================================================================
# Lint: Tests creating EnvActorBase must initialize action_queue
# =============================================================================


def _find_create_test_actor_functions(tree: ast.AST) -> list[ast.FunctionDef]:
    """Find functions that create EnvActorBase for testing."""
    results = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            # Look for functions that create EnvActorBase
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    if isinstance(child.func, ast.Name) and child.func.id == "EnvActorBase":
                        results.append(node)
                        break
    return results


def test_test_actor_initializes_action_queue():
    """
    Tests that create EnvActorBase must initialize action_queue.

    Bug: EnvActorBase.action_queue starts as None and is initialized in async _run().
    Tests that call receive_action() without initializing action_queue get:
      AttributeError: 'NoneType' object has no attribute 'put_nowait'

    Fix: Add actor.action_queue = asyncio.Queue() after creating the actor.
    """
    test_files = list(Path("tests/rollout").rglob("test_*.py"))
    violations = []

    for path in test_files:
        text = _read(str(path))

        # Skip if file doesn't create EnvActorBase
        if "EnvActorBase" not in text:
            continue

        # Check if file initializes action_queue after creating actor
        # Pattern: should have "action_queue = asyncio.Queue()" somewhere
        has_queue_init = re.search(r"\.action_queue\s*=\s*asyncio\.Queue\(\)", text)

        # Check if file calls receive_action (which needs action_queue)
        uses_receive_action = "receive_action" in text

        if uses_receive_action and not has_queue_init:
            violations.append(
                f"{path}: Creates EnvActorBase and calls receive_action() but doesn't "
                f"initialize action_queue. Add: actor.action_queue = asyncio.Queue()"
            )

    assert not violations, "Missing action_queue initialization:\n" + "\n".join(violations)


# =============================================================================
# Lint: Tests calling start_episode must mock CDP operations
# =============================================================================


def _has_method_call(tree: ast.AST, method_name: str) -> list[int]:
    """Find lines with actual method calls like actor.start_episode(...)."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Check for attribute call: something.start_episode(...)
            if isinstance(node.func, ast.Attribute) and node.func.attr == method_name:
                lines.append(node.lineno)
    return lines


def test_start_episode_mocks_cdp_operations():
    """
    Tests that call actor.start_episode() must mock CDP operations to avoid hanging.

    Bug: EnvActorBase.start_episode() calls _reset_environment(), _load_task(), and
    _produce_observation() which do real CDP work. Without mocks, tests hang waiting
    for a CDP connection that doesn't exist.

    Fix: Mock these methods before calling start_episode():
        actor._reset_environment = AsyncMock()
        actor._load_task = AsyncMock()
        actor._produce_observation = AsyncMock()
    """
    test_files = list(Path("tests/rollout").rglob("test_*.py"))
    violations = []

    for path in test_files:
        text = _read(str(path))
        tree = _load_ast(str(path))

        # Find actual method calls to start_episode (not just string matches)
        call_lines = _has_method_call(tree, "start_episode")
        if not call_lines:
            continue

        # Check if CDP operations are mocked
        # These must all be mocked for start_episode to not hang
        required_mocks = [
            "_reset_environment",
            "_load_task",
            "_produce_observation",
        ]

        # Find functions/methods that contain start_episode method calls
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            # Check if this function has a start_episode method call
            func_call_lines = _has_method_call(node, "start_episode")
            if not func_call_lines:
                continue

            # Check if required mocks are present in this function
            func_src = ast.get_source_segment(text, node) or ""
            missing_mocks = [m for m in required_mocks if m not in func_src]

            if missing_mocks:
                violations.append(
                    f"{path}:{node.lineno} {node.name}() calls actor.start_episode() but doesn't "
                    f"mock: {', '.join(missing_mocks)}"
                )

    assert not violations, "start_episode called without CDP mocks:\n" + "\n".join(violations)


# =============================================================================
# Lint: Tests with workers_per_node > 1 must set cdp_isolation
# =============================================================================


def _extract_rollout_config_calls(tree: ast.AST) -> list[tuple[int, ast.Call]]:
    """Find RolloutConfig(...) calls with their line numbers."""
    results = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "RolloutConfig":
                results.append((node.lineno, node))
    return results


def test_workers_per_node_requires_cdp_isolation():
    """
    Tests using workers_per_node > 1 must explicitly set cdp_isolation='per_worker_tabs'.

    Bug: RolloutConfig validates that workers_per_node > 1 requires cdp_isolation='per_worker_tabs'.
    Tests that use RolloutConfig(workers_per_node=2) without cdp_isolation fail with:
      ValueError: workers_per_node > 1 requires cdp_isolation='per_worker_tabs'

    Fix: Add cdp_isolation="per_worker_tabs" to config:
        RolloutConfig(workers_per_node=2, cdp_isolation="per_worker_tabs")
    """
    test_files = list(Path("tests/rollout").rglob("test_*.py"))
    violations = []

    for path in test_files:
        text = _read(str(path))

        # Skip if file doesn't use RolloutConfig
        if "RolloutConfig" not in text:
            continue

        tree = _load_ast(str(path))

        for lineno, call in _extract_rollout_config_calls(tree):
            # Check if workers_per_node is set to > 1
            workers_per_node_value = None
            has_cdp_isolation = False

            for kw in call.keywords:
                if kw.arg == "workers_per_node":
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                        workers_per_node_value = kw.value.value
                if kw.arg == "cdp_isolation":
                    has_cdp_isolation = True

            # If workers_per_node > 1 and no cdp_isolation, flag it
            if workers_per_node_value is not None and workers_per_node_value > 1 and not has_cdp_isolation:
                violations.append(
                    f"{path}:{lineno} RolloutConfig(workers_per_node={workers_per_node_value}) "
                    f"requires cdp_isolation='per_worker_tabs'"
                )

    assert not violations, "workers_per_node > 1 without cdp_isolation:\n" + "\n".join(violations)
