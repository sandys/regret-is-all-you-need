"""
Lint tests for Design2Code action support.

Per CODEX-RAY-SERVE.md (lines 67-77, 103-106):
- ActionType enum must include SUBMIT
- _parse_action_string must handle <action>{...json...}</action> format
- W8RLAction model supports submit type with content field
"""

import ast
from pathlib import Path
import pytest


def get_messages_source_path() -> Path:
    """Get path to messages.py source file."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "rollout" / "messages.py"


def get_env_actor_source_path() -> Path:
    """Get path to env_actor.py source file."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "rollout" / "env_actor.py"


def get_openenv_models_path() -> Path:
    """Get path to openenv/models.py source file."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "models.py"


def test_action_type_includes_submit():
    """ActionType enum must include SUBMIT."""
    from w8_rl.rollout.messages import ActionType

    # Check that SUBMIT is a valid ActionType
    assert hasattr(ActionType, "SUBMIT"), (
        "ActionType enum must include SUBMIT for Design2Code HTML submission"
    )
    assert ActionType.SUBMIT.value == "submit", (
        "ActionType.SUBMIT must have value 'submit'"
    )


def test_action_spec_has_content_field():
    """ActionSpec must have content field for HTML payload."""
    from w8_rl.rollout.messages import ActionSpec

    # Create ActionSpec with content
    spec = ActionSpec(type="submit", content="<html><body>Test</body></html>")
    assert spec.content == "<html><body>Test</body></html>", (
        "ActionSpec must support content field"
    )


def test_action_spec_content_in_to_dict():
    """ActionSpec.to_dict() must include content field."""
    from w8_rl.rollout.messages import ActionSpec, ActionType

    spec = ActionSpec(type=ActionType.SUBMIT, content="<html>test</html>")
    d = spec.to_dict()

    assert "content" in d, "ActionSpec.to_dict() must include content"
    assert d["content"] == "<html>test</html>"


def test_action_spec_from_dict_with_content():
    """ActionSpec.from_dict() must parse content field."""
    from w8_rl.rollout.messages import ActionSpec, ActionType

    data = {
        "type": "submit",
        "content": "<html>from dict</html>",
    }
    spec = ActionSpec.from_dict(data)

    assert spec.type == ActionType.SUBMIT
    assert spec.content == "<html>from dict</html>"


def test_action_parser_handles_json_tags():
    """_parse_action_string must handle <action>{...json...}</action> format."""
    source_path = get_env_actor_source_path()
    source = source_path.read_text()

    # Check for JSON tag parsing pattern
    assert "<action" in source and "json.loads" in source, (
        "_parse_action_string must parse <action>JSON</action> format"
    )


def test_action_parser_parses_submit_action():
    """_parse_action_string must correctly parse SUBMIT action."""
    from w8_rl.rollout.env_actor import EnvActorBase
    from w8_rl.rollout.config import RolloutConfig
    from w8_rl.rollout.messages import ActionType

    # Create instance for testing
    actor = EnvActorBase(env_id=0, config=RolloutConfig())

    # Test <action>JSON</action> format
    action_str = '<action>{"type":"submit","content":"<html>test</html>"}</action>'
    spec = actor._parse_action_string(action_str)

    assert spec.type == ActionType.SUBMIT, (
        f"Parser should recognize SUBMIT type, got {spec.type}"
    )
    assert spec.content == "<html>test</html>", (
        f"Parser should extract content field, got {spec.content}"
    )


def test_action_parser_parses_json_directly():
    """_parse_action_string must parse raw JSON actions."""
    from w8_rl.rollout.env_actor import EnvActorBase
    from w8_rl.rollout.config import RolloutConfig
    from w8_rl.rollout.messages import ActionType

    actor = EnvActorBase(env_id=0, config=RolloutConfig())

    # Test raw JSON format
    action_str = '{"type":"submit","content":"<html>raw</html>"}'
    spec = actor._parse_action_string(action_str)

    assert spec.type == ActionType.SUBMIT
    assert spec.content == "<html>raw</html>"


def test_w8rl_action_supports_submit():
    """W8RLAction model must support submit type with content."""
    from w8_rl.openenv.models import W8RLAction

    # Create action with submit type
    action = W8RLAction(type="submit", content="<html>openenv</html>")

    assert action.type == "submit"
    assert action.content == "<html>openenv</html>"


def test_w8rl_action_content_in_to_dict():
    """W8RLAction.to_dict() must include content field."""
    from w8_rl.openenv.models import W8RLAction

    action = W8RLAction(type="submit", content="<html>test</html>")
    d = action.to_dict()

    assert "content" in d, "W8RLAction.to_dict() must include content"
    assert d["content"] == "<html>test</html>"


def test_env_actor_has_evaluate_design2code():
    """EnvActorBase must have _evaluate_design2code method for SUBMIT handling."""
    from w8_rl.rollout.env_actor import EnvActorBase

    assert hasattr(EnvActorBase, "_evaluate_design2code"), (
        "EnvActorBase must have _evaluate_design2code method for Design2Code evaluation"
    )


def test_design2code_uses_ground_truth_metrics():
    """_evaluate_design2code must compute ground-truth metrics (5 signals)."""
    source_path = get_env_actor_source_path()
    source = source_path.read_text()

    assert "compute_ground_truth_from_paths" in source, (
        "_evaluate_design2code must call compute_ground_truth_from_paths"
    )
    assert "include_clip=True" in source and "include_text=True" in source, (
        "_evaluate_design2code must request CLIP and text metrics"
    )
    assert "\"ground_truth\"" in source, (
        "_evaluate_design2code must populate ground_truth signals"
    )


def test_ground_truth_metrics_used_as_dataclass_not_dict():
    """
    Regression lint: compute_ground_truth_from_paths returns GroundTruthMetrics.

    Using dict-style .get(...) on it causes runtime AttributeError and stalls runs.
    """
    source_path = get_env_actor_source_path()
    source = source_path.read_text()

    assert "gt_metrics.to_dict()" in source, (
        "EnvActor must serialize GroundTruthMetrics via to_dict() for signals"
    )
    assert "gt_metrics.combined" in source, (
        "EnvActor must read combined score via gt_metrics.combined"
    )
    assert "gt_metrics.get(" not in source, (
        "Do not use dict-style .get(...) on GroundTruthMetrics dataclass"
    )


def test_no_invalid_design2code_import():
    """EnvActor must not import non-existent w8_rl.rewards.design2code module."""
    import re
    source_path = get_env_actor_source_path()
    source = source_path.read_text()

    # Allow design2code_eval, but forbid bare design2code module
    pattern = r"w8_rl\\.rewards\\.design2code(?!_eval)"
    assert re.search(pattern, source) is None, (
        "Remove invalid import w8_rl.rewards.design2code (module does not exist)"
    )


def test_step_external_handles_submit_action():
    """step_external must handle SUBMIT action as terminal."""
    source_path = get_env_actor_source_path()
    source = source_path.read_text()

    # Find step_external method
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "step_external":
            method_source = ast.get_source_segment(source, node)

            # Check for SUBMIT handling
            assert "SUBMIT" in method_source or "submit" in method_source.lower(), (
                "step_external must handle SUBMIT action type"
            )
            assert "_evaluate_design2code" in method_source, (
                "step_external must call _evaluate_design2code for SUBMIT actions"
            )
            return

    pytest.fail("step_external method not found")


def test_action_parser_has_html_submit_fallback():
    """
    Regression lint: models may emit raw HTML inside <action> tags.

    The parser must detect <html ...> and convert it into a SUBMIT action
    even when the JSON wrapper is invalid.
    """
    source_path = get_env_actor_source_path()
    source = source_path.read_text()

    assert "find(\"<html\"" in source, (
        "Action parser must detect raw HTML inside action tags"
    )
    assert "ActionType.SUBMIT" in source, (
        "HTML fallback must create a SUBMIT ActionSpec"
    )
