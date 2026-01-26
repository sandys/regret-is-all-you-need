from pathlib import Path


def test_trained_model_ids_use_model_path() -> None:
    root = Path(__file__).parent.parent.parent
    source = (root / "w8_rl" / "tinker" / "compat.py").read_text(encoding="utf-8")
    assert ":train:" in source, "compat.py must detect trained model ids"
    assert "create_sampling_client(model_path=model_path)" in source, (
        "Trained model ids must be passed via model_path to create_sampling_client"
    )
    assert "tinker://" in source, (
        "Trained model ids must be normalized to tinker://<id> for model_path"
    )
