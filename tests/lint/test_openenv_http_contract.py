"""
Lint tests for OpenEnv HTTP contract compliance.

Per CODEX-RAY-SERVE.md (lines 41-48):
- POST /reset accepts {instance_id, problem_statement} only
- POST /step accepts only W8RLAction fields
- Session/epoch/step tracking is server-side only
"""

from pathlib import Path
import pytest


def get_serve_app_path() -> Path:
    """Get path to serve_app.py source file."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"


def test_reset_uses_instance_id():
    """ResetRequest must use instance_id, not task_id."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    # Check ResetRequest class
    reset_start = source.find("class ResetRequest")
    if reset_start == -1:
        pytest.fail("ResetRequest class not found")

    # Find next class definition
    next_class = source.find("\nclass ", reset_start + 1)
    reset_body = source[reset_start:next_class] if next_class > 0 else source[reset_start:reset_start+500]

    assert "instance_id" in reset_body, (
        "ResetRequest must have instance_id field per OpenEnv spec"
    )


def test_reset_does_not_require_task_id():
    """ResetRequest must NOT require task_id field."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    # Check ResetRequest class
    reset_start = source.find("class ResetRequest")
    next_class = source.find("\nclass ", reset_start + 1)
    reset_body = source[reset_start:next_class] if next_class > 0 else source[reset_start:reset_start+500]

    # task_id should not be a required field in ResetRequest
    # It's OK if it appears as a local variable, but not as a class field
    lines = reset_body.split('\n')
    for line in lines:
        # Skip comments and method definitions
        if line.strip().startswith('#') or 'def ' in line:
            continue
        # Check for task_id as a field definition (with type annotation)
        if 'task_id:' in line and 'str' in line:
            pytest.fail("ResetRequest must NOT have task_id as a required field")


def test_step_request_no_session_id_required():
    """StepRequest must NOT require session_id (server tracks internally)."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    # Check StepRequest class
    step_start = source.find("class StepRequest")
    if step_start == -1:
        pytest.fail("StepRequest class not found")

    next_class = source.find("\nclass ", step_start + 1)
    step_body = source[step_start:next_class] if next_class > 0 else source[step_start:step_start+500]

    # session_id should not be a field in StepRequest
    lines = step_body.split('\n')
    for line in lines:
        if line.strip().startswith('#') or 'def ' in line:
            continue
        if 'session_id:' in line and 'str' in line:
            pytest.fail("StepRequest must NOT require session_id (server-side tracking)")


def test_step_request_no_epoch_required():
    """StepRequest must NOT require epoch (server tracks internally)."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    step_start = source.find("class StepRequest")
    next_class = source.find("\nclass ", step_start + 1)
    step_body = source[step_start:next_class] if next_class > 0 else source[step_start:step_start+500]

    lines = step_body.split('\n')
    for line in lines:
        if line.strip().startswith('#') or 'def ' in line:
            continue
        if 'epoch:' in line and 'int' in line:
            pytest.fail("StepRequest must NOT require epoch (server-side tracking)")


def test_step_request_no_step_id_required():
    """StepRequest must NOT require step_id (server tracks internally)."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    step_start = source.find("class StepRequest")
    next_class = source.find("\nclass ", step_start + 1)
    step_body = source[step_start:next_class] if next_class > 0 else source[step_start:step_start+500]

    lines = step_body.split('\n')
    for line in lines:
        if line.strip().startswith('#') or 'def ' in line:
            continue
        if 'step_id:' in line and 'int' in line:
            pytest.fail("StepRequest must NOT require step_id (server-side tracking)")


def test_step_request_has_action_fields():
    """StepRequest must have W8RLAction fields (type, content, etc.)."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    step_start = source.find("class StepRequest")
    next_class = source.find("\nclass ", step_start + 1)
    step_body = source[step_start:next_class] if next_class > 0 else source[step_start:step_start+500]

    # Must have type field for action type
    assert "type:" in step_body or "type :" in step_body, (
        "StepRequest must have 'type' field from W8RLAction"
    )


def test_server_tracks_session_id():
    """OpenEnvDeployment must track session_id server-side."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    # Check for server-side session tracking
    assert "_current_session_id" in source, (
        "OpenEnvDeployment must track _current_session_id server-side"
    )


def test_server_tracks_epoch():
    """OpenEnvDeployment must track epoch server-side."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    assert "_current_epoch" in source, (
        "OpenEnvDeployment must track _current_epoch server-side"
    )


def test_server_tracks_step_id():
    """OpenEnvDeployment must track step_id server-side."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    assert "_current_step_id" in source, (
        "OpenEnvDeployment must track _current_step_id server-side"
    )


def test_state_endpoint_exists():
    """GET /state endpoint must exist."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    assert '@app.get("/state")' in source or "@app.get('/state')" in source, (
        "GET /state endpoint must exist per OpenEnv spec"
    )


def test_websocket_step_exists():
    """WebSocket /step endpoint must exist."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    assert '@app.websocket("/step")' in source or "@app.websocket('/step')" in source, (
        "WebSocket /step endpoint must exist per OpenEnv spec"
    )


def test_reset_closes_previous_session():
    """POST /reset must close any existing session (single-session semantics)."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    # Find reset method
    reset_start = source.find("async def reset(")
    if reset_start == -1:
        pytest.fail("reset endpoint method not found")

    # Find next method
    next_def = source.find("\n    @app.", reset_start + 1)
    reset_body = source[reset_start:next_def] if next_def > 0 else source[reset_start:reset_start+1500]

    assert "_close_current_session" in reset_body or "close_session" in reset_body, (
        "/reset must close any existing session for single-session semantics"
    )


def test_step_uses_server_tracked_state():
    """POST /step must use server-tracked epoch/step_id."""
    source_path = get_serve_app_path()
    source = source_path.read_text()

    # Find step POST method
    step_start = source.find("async def step(self, request: StepRequest)")
    if step_start == -1:
        pytest.fail("step endpoint method not found")

    # Find next method
    next_def = source.find("\n    @app.", step_start + 1)
    step_body = source[step_start:next_def] if next_def > 0 else source[step_start:step_start+1500]

    # Must use self._current_epoch and self._current_step_id
    assert "_current_epoch" in step_body, (
        "/step must use server-tracked _current_epoch"
    )
    assert "_current_step_id" in step_body, (
        "/step must use server-tracked _current_step_id"
    )
