import ast
from pathlib import Path


def test_ray_backed_env_serve_url_requires_2xx():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "ray_backed_env.py"
    source = path.read_text()
    tree = ast.parse(source)

    # Ensure _wait_for_serve_url uses < 300 (not < 500)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_wait_for_serve_url":
            if "< 300" in source:
                return
            raise AssertionError("_wait_for_serve_url must require 2xx (resp.status < 300)")

    raise AssertionError("_wait_for_serve_url not found")
