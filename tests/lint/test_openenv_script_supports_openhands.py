import ast
from pathlib import Path


def test_openenv_script_supports_openhands_flag():
    """OpenEnv design2code runner must accept --use-openhands flag."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "add_argument":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and arg.value == "--use-openhands":
                        return

    raise AssertionError("run_design2code_openenv.py missing --use-openhands flag")
