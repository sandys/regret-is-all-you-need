from pathlib import Path
import re


def _get_section(source: str, start_pat: str, end_pat: str) -> str:
    start = re.search(start_pat, source)
    end = re.search(end_pat, source)
    if not start or not end or end.start() <= start.end():
        return ""
    return source[start.end():end.start()]


def test_envactor_has_permanent_degraded_flag():
    path = Path("w8_rl/rollout/env_actor.py")
    source = path.read_text()
    assert "_permanently_degraded" in source, "EnvActor must track permanent degradation state"


def test_envactor_guards_start_episode_on_permanent_degraded():
    source = Path("w8_rl/rollout/env_actor.py").read_text()
    block = _get_section(source, r"def start_episode\(", r"def _episode_loop")
    assert "self._permanently_degraded" in block, "start_episode must guard permanently degraded envs"


def test_envactor_guards_reset_external_on_permanent_degraded():
    source = Path("w8_rl/rollout/env_actor.py").read_text()
    block = _get_section(source, r"def reset_external\(", r"def step_external\(")
    assert "self._permanently_degraded" in block, "reset_external must guard permanently degraded envs"
