from pathlib import Path

def test_openenv_runner_persists_generated_html():
    """
    OpenEnv runner must persist generated HTML to 'agent_patch.diff' and
    the raw response to 'openenv_response.json' in the structured output directory.
    """
    code = Path("scripts/run_design2code_openenv.py").read_text(encoding="utf-8")
    assert "agent_patch.diff" in code, "OpenEnv runner must save generated HTML to agent_patch.diff"
    assert "openenv_response.json" in code, "OpenEnv runner must save raw response to openenv_response.json"
    assert "output/openenv_instances" in code, "OpenEnv runner must use the dedicated output/openenv_instances directory"