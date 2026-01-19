import ast
from pathlib import Path


TARGETS = [
    Path("w8_rl/rewards/chromiumrl.py"),
    Path("w8_rl/rewards/semantic_reward.py"),
]

TEST_ROOT = Path("tests")


def _iter_send_calls(tree: ast.AST):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "send":
            yield node


def test_cdp_send_requires_session_id_kwarg():
    """
    Enforce session_id propagation for CDP send calls in reward code.

    Per-worker tab routing relies on session_id; missing it silently routes to
    the default tab and corrupts reward signals. This is a static lint check.
    """
    failures = []

    for path in TARGETS:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        for node in _iter_send_calls(tree):
            has_session_id_kw = any(
                kw.arg == "session_id" for kw in node.keywords if kw.arg is not None
            )
            if not has_session_id_kw:
                failures.append(f"{path}:{node.lineno} missing session_id kwarg")

    assert not failures, "Missing session_id kwarg in:\n" + "\n".join(failures)


def test_tests_do_not_call_cdp_send_without_session_id():
    """
    Apply the same lint to test files.

    Tests that call cdp_client.send should include session_id to reflect
    per-worker tab routing, even in mocks or helpers.
    """
    failures = []

    for path in TEST_ROOT.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        for node in _iter_send_calls(tree):
            has_session_id_kw = any(
                kw.arg == "session_id" for kw in node.keywords if kw.arg is not None
            )
            if not has_session_id_kw:
                failures.append(f"{path}:{node.lineno} missing session_id kwarg")

    assert not failures, "Missing session_id kwarg in tests:\n" + "\n".join(failures)
