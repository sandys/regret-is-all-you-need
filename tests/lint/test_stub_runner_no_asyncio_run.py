import ast
from pathlib import Path


def test_stub_runner_no_direct_asyncio_run():
    """asyncio.run should only appear in _run_coroutine_sync helper."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "stub_runner.py"
    tree = ast.parse(path.read_text())

    allowed_fn = "_run_coroutine_sync"
    # Add parent links for precise check
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            child.parent = parent

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "run" and isinstance(node.func.value, ast.Name):
                    if node.func.value.id == "asyncio":
                        # Walk up to enclosing function
                        fn = node
                        while fn and not isinstance(fn, ast.FunctionDef):
                            fn = getattr(fn, "parent", None)
                        assert fn and fn.name == allowed_fn, (
                            "asyncio.run must only be used inside _run_coroutine_sync"
                        )
