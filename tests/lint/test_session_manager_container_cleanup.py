import ast
from pathlib import Path


def test_session_manager_cleans_container_on_error():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "session_manager.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "create_session":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Try):
                    # Look for _stop_task_container call in except/finally
                    for handler in inner.handlers:
                        for stmt in ast.walk(handler):
                            if isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute):
                                if stmt.func.attr == "_stop_task_container":
                                    return
            raise AssertionError("create_session must stop task container on exceptions")

    raise AssertionError("create_session not found")
