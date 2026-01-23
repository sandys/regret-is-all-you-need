import ast
from pathlib import Path


def test_websocket_validates_w8rl_action():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "step_websocket":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                    if inner.func.attr == "model_validate" and isinstance(inner.func.value, ast.Name):
                        if inner.func.value.id == "W8RLAction":
                            return
            raise AssertionError("step_websocket must validate input with W8RLAction.model_validate")

    raise AssertionError("step_websocket not found")
