from pathlib import Path


def test_model_input_uses_chunks():
    renderer = Path("w8_rl/tinker/renderer.py").read_text()
    compat = Path("w8_rl/tinker/compat.py").read_text()
    assert "ModelInput(chunks=" in renderer, "Renderer must build ModelInput with chunks"
    assert "ModelInput(chunks=" in compat, "Compat create_model_input must use chunks"
