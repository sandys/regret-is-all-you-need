"""
Lint tests for EnvActor external API.

Per CODEX-RAY-SERVE.md:
- reset_external returns (obs_ref, epoch, step_id)
- step_external returns (obs_ref, reward, done, info)
- Sync path does NOT call submit_observation
"""

import ast
import inspect
import pytest
from pathlib import Path


def get_source_path() -> Path:
    """Get path to env_actor.py source file."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "rollout" / "env_actor.py"


def test_reset_external_exists():
    """reset_external method must exist on EnvActorBase."""
    from w8_rl.rollout.env_actor import EnvActorBase

    assert hasattr(EnvActorBase, "reset_external"), (
        "EnvActorBase must have reset_external method"
    )


def test_step_external_exists():
    """step_external method must exist on EnvActorBase."""
    from w8_rl.rollout.env_actor import EnvActorBase

    assert hasattr(EnvActorBase, "step_external"), (
        "EnvActorBase must have step_external method"
    )


def test_close_external_exists():
    """close_external method must exist on EnvActorBase."""
    from w8_rl.rollout.env_actor import EnvActorBase

    assert hasattr(EnvActorBase, "close_external"), (
        "EnvActorBase must have close_external method"
    )


def test_reset_external_is_async():
    """reset_external must be an async method."""
    from w8_rl.rollout.env_actor import EnvActorBase

    method = getattr(EnvActorBase, "reset_external")
    assert inspect.iscoroutinefunction(method), (
        "reset_external must be an async method"
    )


def test_step_external_is_async():
    """step_external must be an async method."""
    from w8_rl.rollout.env_actor import EnvActorBase

    method = getattr(EnvActorBase, "step_external")
    assert inspect.iscoroutinefunction(method), (
        "step_external must be an async method"
    )


def test_close_external_is_async():
    """close_external must be an async method."""
    from w8_rl.rollout.env_actor import EnvActorBase

    method = getattr(EnvActorBase, "close_external")
    assert inspect.iscoroutinefunction(method), (
        "close_external must be an async method"
    )


def test_reset_external_return_type_annotation():
    """reset_external must have correct return type annotation."""
    from w8_rl.rollout.env_actor import EnvActorBase

    method = getattr(EnvActorBase, "reset_external")
    hints = method.__annotations__

    assert "return" in hints, "reset_external must have return type annotation"
    return_hint = str(hints["return"])

    # Should return Tuple[ObsRef, int, int]
    assert "Tuple" in return_hint or "tuple" in return_hint, (
        f"reset_external should return Tuple, got: {return_hint}"
    )


def test_step_external_return_type_annotation():
    """step_external must have correct return type annotation."""
    from w8_rl.rollout.env_actor import EnvActorBase

    method = getattr(EnvActorBase, "step_external")
    hints = method.__annotations__

    assert "return" in hints, "step_external must have return type annotation"
    return_hint = str(hints["return"])

    # Should return Tuple[ObsRef, float, bool, Dict]
    assert "Tuple" in return_hint or "tuple" in return_hint, (
        f"step_external should return Tuple, got: {return_hint}"
    )


def test_step_external_validates_epoch():
    """step_external must validate epoch parameter."""
    source_path = get_source_path()
    source = source_path.read_text()

    # Parse AST
    tree = ast.parse(source)

    # Find step_external method
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "step_external":
            # Check for epoch validation
            source_lines = ast.get_source_segment(source, node)
            assert "epoch" in source_lines and ("!=" in source_lines or "mismatch" in source_lines.lower()), (
                "step_external must validate epoch parameter"
            )
            return

    pytest.fail("step_external method not found")


def test_step_external_validates_step_id():
    """step_external must validate step_id parameter."""
    source_path = get_source_path()
    source = source_path.read_text()

    # Parse AST
    tree = ast.parse(source)

    # Find step_external method
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "step_external":
            source_lines = ast.get_source_segment(source, node)
            assert "step_id" in source_lines and ("!=" in source_lines or "mismatch" in source_lines.lower()), (
                "step_external must validate step_id parameter"
            )
            return

    pytest.fail("step_external method not found")


def test_external_methods_do_not_call_submit_observation():
    """External methods must NOT call submit_observation (sync path)."""
    source_path = get_source_path()
    source = source_path.read_text()

    # Parse AST
    tree = ast.parse(source)

    external_methods = {"reset_external", "step_external", "close_external"}

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name in external_methods:
            # Get method source
            method_source = ast.get_source_segment(source, node)

            # Check for submit_observation calls
            assert "submit_observation" not in method_source, (
                f"{node.name} must NOT call submit_observation "
                "(external API is sync path, not async rollout)"
            )


def test_reset_external_increments_epoch():
    """reset_external must increment epoch for new episode."""
    source_path = get_source_path()
    source = source_path.read_text()

    # Find reset_external method
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "reset_external":
            method_source = ast.get_source_segment(source, node)

            # Check for epoch increment
            assert "self.epoch" in method_source and "+=" in method_source, (
                "reset_external must increment self.epoch"
            )
            return

    pytest.fail("reset_external method not found")


def test_step_external_increments_step_id():
    """step_external must increment step_id after successful execution."""
    source_path = get_source_path()
    source = source_path.read_text()

    # Find step_external method
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "step_external":
            method_source = ast.get_source_segment(source, node)

            # Check for step_id increment
            assert "self.step_id" in method_source and "+=" in method_source, (
                "step_external must increment self.step_id"
            )
            return

    pytest.fail("step_external method not found")
