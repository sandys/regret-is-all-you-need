import ast
from pathlib import Path


def test_openenv_uses_await_ray_helper():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"
    tree = ast.parse(path.read_text())

    has_helper = False
    uses_helper = False
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_await_ray":
            has_helper = True
        if isinstance(node, ast.AsyncFunctionDef) and node.name in {"reset", "step", "close"}:
            for inner in ast.walk(node):
                if isinstance(inner, ast.Await) and isinstance(inner.value, ast.Call):
                    call = inner.value
                    if isinstance(call.func, ast.Attribute) and call.func.attr == "_await_ray":
                        uses_helper = True
                        break

    assert has_helper, "serve_app.py must define _await_ray helper with timeout"
    assert uses_helper, "serve_app.py must use _await_ray in reset/step/close"
