import ast
from pathlib import Path


def test_serve_app_close_has_no_body():
    """serve_app /close should not require request body."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "close":
            # method signature should only have self
            arg_names = [arg.arg for arg in node.args.args]
            assert arg_names == ["self"], (
                "OpenEnv /close should not require a request body"
            )
            return

    raise AssertionError("close() endpoint not found in serve_app.py")
