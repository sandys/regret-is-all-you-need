import ast
from pathlib import Path


def test_close_external_sets_ready():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "rollout" / "env_actor.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "close_external":
            # Look for assignment to self.state = EnvState.READY
            for inner in ast.walk(node):
                if isinstance(inner, ast.Assign):
                    if len(inner.targets) == 1 and isinstance(inner.targets[0], ast.Attribute):
                        if inner.targets[0].attr == "state":
                            if isinstance(inner.value, ast.Attribute) and inner.value.attr == "READY":
                                return
            raise AssertionError("close_external must set state to EnvState.READY")

    raise AssertionError("close_external not found")
