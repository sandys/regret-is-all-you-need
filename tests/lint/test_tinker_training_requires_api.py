from pathlib import Path


def test_training_script_requires_real_api_or_explicit_mock() -> None:
    script = Path("scripts/train_design2code_tinker.py").read_text()

    assert "W8RL_TINKER_ALLOW_MOCK_TRAINING" in script
    assert "Tinker SDK does not expose a training API" in script
