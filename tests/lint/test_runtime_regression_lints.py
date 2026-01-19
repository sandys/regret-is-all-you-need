import ast
from pathlib import Path


def _find_fair_scheduler_get_batch() -> ast.FunctionDef:
    source = Path("w8_rl/rollout/flow_control.py").read_text()
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "FairScheduler":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "get_batch":
                    return item

    raise AssertionError("FairScheduler.get_batch not found")


def _test_has_len_batch_lt_max(test: ast.AST) -> bool:
    if isinstance(test, ast.BoolOp):
        return any(_test_has_len_batch_lt_max(value) for value in test.values)

    if isinstance(test, ast.Compare):
        if len(test.ops) != 1 or len(test.comparators) != 1:
            return False

        op = test.ops[0]
        left = test.left
        right = test.comparators[0]

        def is_len_batch(expr: ast.AST) -> bool:
            return (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Name)
                and expr.func.id == "len"
                and len(expr.args) == 1
                and isinstance(expr.args[0], ast.Name)
                and expr.args[0].id == "batch"
            )

        def is_max_size(expr: ast.AST) -> bool:
            return isinstance(expr, ast.Name) and expr.id == "max_size"

        if isinstance(op, ast.Lt):
            return (is_len_batch(left) and is_max_size(right)) or (
                is_max_size(left) and is_len_batch(right)
            )

    return False


def test_fair_scheduler_get_batch_fills_to_max_size():
    """Regression lint: get_batch should loop until max_size or queues empty."""
    func = _find_fair_scheduler_get_batch()

    has_fill_loop = False
    for node in ast.walk(func):
        if isinstance(node, ast.While) and _test_has_len_batch_lt_max(node.test):
            has_fill_loop = True
            break

    assert has_fill_loop, (
        "FairScheduler.get_batch should loop while len(batch) < max_size "
        "to fill batches from a single env when needed."
    )


def test_no_run_until_complete_in_rollout_tests():
    """Regression lint: avoid get_event_loop().run_until_complete in tests."""
    offenders = []
    for path in Path("tests/rollout").rglob("test_*.py"):
        content = path.read_text()
        if "get_event_loop().run_until_complete" in content:
            offenders.append(str(path))

    assert not offenders, (
        "Use asyncio.run or pytest.mark.asyncio instead of "
        "get_event_loop().run_until_complete in tests. "
        f"Offenders: {offenders}"
    )


def _find_navigate_and_enable_chromiumrl() -> ast.AST:
    source = Path("w8_rl/rewards/chromiumrl.py").read_text()
    tree = ast.parse(source)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "navigate_and_enable_chromiumrl":
            return node

    raise AssertionError("navigate_and_enable_chromiumrl not found")


def test_chromiumrl_does_not_overwrite_cdp_session_id():
    """
    Regression lint: avoid overwriting CDP target session_id with ChromiumRL session ID.
    """
    func = _find_navigate_and_enable_chromiumrl()

    for node in ast.walk(func):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            else:
                targets = [node.target]

            for target in targets:
                if isinstance(target, ast.Name) and target.id == "session_id":
                    assert False, (
                        "navigate_and_enable_chromiumrl must not assign to session_id; "
                        "keep CDP session_id separate from ChromiumRL session IDs."
                    )


def test_chromiumrl_reload_uses_cdp_session_id():
    """Regression lint: Page.reload must use the CDP session_id."""
    func = _find_navigate_and_enable_chromiumrl()
    reload_calls = []

    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "send":
            continue
        if not node.args:
            continue
        first_arg = node.args[0]
        if not isinstance(first_arg, ast.Constant):
            continue
        if first_arg.value != "Page.reload":
            continue
        reload_calls.append(node)

    assert reload_calls, "navigate_and_enable_chromiumrl must call Page.reload"

    allowed_names = {"session_id", "cdp_session_id"}
    for call in reload_calls:
        session_kw = None
        for kw in call.keywords:
            if kw.arg == "session_id":
                session_kw = kw
                break

        assert session_kw is not None, "Page.reload must pass session_id for tab targeting"
        assert isinstance(session_kw.value, ast.Name) and session_kw.value.id in allowed_names, (
            "Page.reload should use the CDP session_id (session_id/cdp_session_id), "
            "not the ChromiumRL session ID."
        )
