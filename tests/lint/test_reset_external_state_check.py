import ast
from pathlib import Path


def test_reset_external_has_strict_state_check():
    """reset_external must raise on invalid state (not just warn)."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "rollout" / "env_actor.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "reset_external":
            has_state_check = False
            for inner in ast.walk(node):
                if isinstance(inner, ast.If):
                    # Look for "self.state not in (...)"
                    test = inner.test
                    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Attribute):
                        if test.left.attr == "state" and any(
                            isinstance(op, ast.NotIn) for op in test.ops
                        ):
                            # Require a Raise in the body
                            if any(isinstance(stmt, ast.Raise) for stmt in inner.body):
                                has_state_check = True
                                break
            assert has_state_check, (
                "reset_external must raise on invalid state "
                "(self.state not in READY/BOOTING/DEGRADED)."
            )
            return

    raise AssertionError("reset_external function not found")
