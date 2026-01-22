import ast
from pathlib import Path


def test_openenv_script_supports_no_start_server_flag():
    """OpenEnv runner must accept --no-start-server flag."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and arg.value == "--no-start-server":
                        return

    raise AssertionError("run_design2code_openenv.py missing --no-start-server flag")
