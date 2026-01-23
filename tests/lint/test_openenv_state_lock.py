import ast
from pathlib import Path


def test_openenv_has_state_lock():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"
    source = path.read_text()
    tree = ast.parse(source)

    has_lock_attr = "self._state_lock" in source
    assert has_lock_attr, "serve_app.py must define self._state_lock"

    required_funcs = {"reset", "step", "close", "state"}
    found = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name in required_funcs:
            for inner in ast.walk(node):
                if isinstance(inner, ast.AsyncWith):
                    for item in inner.items:
                        ctx = item.context_expr
                        if isinstance(ctx, ast.Attribute) and ctx.attr == "_state_lock":
                            found.add(node.name)
                            break

    missing = required_funcs - found
    assert not missing, f"Missing state lock in: {sorted(missing)}"
