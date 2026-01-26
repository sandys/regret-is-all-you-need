from pathlib import Path


def _read(path_parts: list[str]) -> str:
    root = Path(__file__).parent.parent.parent
    path = root.joinpath(*path_parts)
    return path.read_text(encoding="utf-8")


def test_tinker_training_client_exposes_model_id_accessor() -> None:
    source = _read(["w8_rl", "tinker", "training.py"])
    assert "def get_training_model_id_async" in source, (
        "TinkerTrainingClient must expose get_training_model_id_async() "
        "so training can persist a usable model id."
    )
    assert "def save_weights_for_sampler_async" in source, (
        "TinkerTrainingClient must expose save_weights_for_sampler_async() "
        "so trained weights can be sampled."
    )


def test_tinker_training_summary_persists_model_id() -> None:
    source = _read(["scripts", "train_design2code_tinker.py"])
    assert '"trained_model_id"' in source or "'trained_model_id'" in source, (
        "training_summary.json must include trained_model_id for evaluation."
    )
    assert "trained_model_id.txt" in source, (
        "Training must persist trained_model_id.txt so eval can be automated."
    )
    assert '"trained_sampler_path"' in source or "'trained_sampler_path'" in source, (
        "training_summary.json must include trained_sampler_path for sampling."
    )
    assert "trained_sampler_path.txt" in source, (
        "Training must persist trained_sampler_path.txt for evaluation."
    )
    assert "save_weights_for_sampler" in source, (
        "Training must export sampler weights; raw model ids are not sampleable."
    )
