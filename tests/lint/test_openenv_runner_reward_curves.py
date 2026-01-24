from pathlib import Path

def test_openenv_runner_supports_episodes_and_steps_outputs():
    """
    OpenEnv runner must support multi-episode runs and save structured episode-level outputs.
    """
    code = Path("scripts/run_design2code_openenv.py").read_text(encoding="utf-8")
    assert "--episodes" in code, "OpenEnv runner must support --episodes argument"
    assert "_save_artifacts" in code, "OpenEnv runner should have a _save_artifacts helper function"
    assert "openenv_instances" in code, "OpenEnv runner must use 'output/openenv_instances' for episode outputs"
    assert "openenv_response.json" in code, "OpenEnv runner must save raw server response as openenv_response.json"
    assert "rewards.json" in code, "OpenEnv runner must save episode rewards as rewards.json"
    assert "agent_patch.diff" in code, "OpenEnv runner must save agent HTML as agent_patch.diff"