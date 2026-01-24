from pathlib import Path


def test_tinker_env_ids_not_constant_zero():
    code = Path("w8_rl/tinker/dataset.py").read_text(encoding="utf-8")
    assert "env_id=0" not in code, "Tinker EnvActor must not use env_id=0"
