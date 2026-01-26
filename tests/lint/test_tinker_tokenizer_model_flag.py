from pathlib import Path


def test_tinker_tokenizer_model_flag_and_fallback() -> None:
    """
    Trained sampler paths (tinker://...) are not valid HF tokenizer ids.

    The runner must accept a separate tokenizer model and fall back to it.
    """
    src = Path("scripts/run_design2code_tinker.py").read_text(encoding="utf-8")
    assert "--tokenizer-model" in src
    assert "args.tokenizer_model" in src
    assert "Falling back to tokenizer model" in src

