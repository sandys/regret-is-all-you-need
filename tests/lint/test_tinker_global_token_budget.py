from pathlib import Path


def test_tinker_runner_has_global_token_budget() -> None:
    runner = Path("scripts/run_design2code_tinker.py").read_text()

    assert "--max-total-tokens" in runner
    assert "Max total tokens budget reached" in runner
    assert "\"total_tokens\"" in runner or "total_tokens" in runner
    assert "max_total_tokens" in runner
