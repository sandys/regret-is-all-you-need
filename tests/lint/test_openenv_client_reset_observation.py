import ast
from pathlib import Path


def test_openenv_client_reset_handles_observation_wrapper():
    """Client reset must handle serve_app response wrapper."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "client.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "reset":
            has_wrapper = False
            for inner in ast.walk(node):
                if isinstance(inner, ast.Compare):
                    if isinstance(inner.left, ast.Constant) and inner.left.value == "observation":
                        has_wrapper = True
            assert has_wrapper, (
                "W8RLEnvClient.reset must handle response with 'observation' wrapper"
            )
            return

    raise AssertionError("reset() not found in W8RLEnvClient")
