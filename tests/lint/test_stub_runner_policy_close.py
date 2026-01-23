import ast
from pathlib import Path


def test_basepolicy_has_close():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "stub_runner.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "BasePolicy":
            if any(isinstance(inner, ast.FunctionDef) and inner.name == "close" for inner in node.body):
                return
            raise AssertionError("BasePolicy must define close()")

    raise AssertionError("BasePolicy class not found")


def test_run_evaluation_calls_policy_close():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "stub_runner.py"
    tree = ast.parse(path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_evaluation":
            # Look for policy.close() call in finally block
            for inner in ast.walk(node):
                if isinstance(inner, ast.Try) and inner.finalbody:
                    for stmt in inner.finalbody:
                        if isinstance(stmt, ast.Try):
                            continue
                        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                            call = stmt.value
                            if isinstance(call.func, ast.Attribute) and call.func.attr == "close":
                                return
            raise AssertionError("run_evaluation must call policy.close() in finally")

    raise AssertionError("run_evaluation not found")
