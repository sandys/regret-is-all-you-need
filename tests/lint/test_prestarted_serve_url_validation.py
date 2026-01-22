import ast
from pathlib import Path


def test_prestarted_serve_url_validation():
    """Pre-started container mode must validate serve_url before reset."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "ray_backed_env.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "init":
            for inner in ast.walk(node):
                if isinstance(inner, ast.If):
                    if isinstance(inner.test, ast.Name) and inner.test.id == "PRE_STARTED_CONTAINER_MODE":
                        calls_wait = any(
                            isinstance(stmt, ast.Expr)
                            and isinstance(stmt.value, ast.Call)
                            and isinstance(stmt.value.func, ast.Attribute)
                            and stmt.value.func.attr == "_wait_for_serve_url"
                            for stmt in inner.body
                        )
                        assert calls_wait, (
                            "Pre-started container mode must call _wait_for_serve_url "
                            "to validate serve_url before reset_external."
                        )
                        return

    raise AssertionError("init() with PRE_STARTED_CONTAINER_MODE block not found")
