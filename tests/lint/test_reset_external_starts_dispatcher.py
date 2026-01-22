import ast
from pathlib import Path


def test_reset_external_starts_op_dispatcher():
    """reset_external must ensure OperationDispatcher is started."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "rollout" / "env_actor.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "reset_external":
            has_start_call = False
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    func = inner.func
                    if isinstance(func, ast.Attribute) and func.attr == "start":
                        value = func.value
                        if isinstance(value, ast.Attribute) and value.attr == "_op_dispatcher":
                            has_start_call = True
                            break
            assert has_start_call, (
                "reset_external must start OperationDispatcher "
                "before submitting operations."
            )
            return

    raise AssertionError("reset_external function not found")
