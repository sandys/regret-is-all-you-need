from pathlib import Path


def test_openenv_runner_persists_generated_html():
    """OpenEnv runner must persist generated HTML like SkyRL."""
    code = Path("scripts/run_design2code_openenv.py").read_text(encoding="utf-8")
    assert ".generated.html" in code
