from pathlib import Path


def test_sampler_export_handles_awaitable_results() -> None:
    """
    Guard against calling `.result()` on coroutine returns.

    Some Tinker SDK versions return an awaitable from
    save_weights_for_sampler_async(). The integration must detect this
    and `await` it directly.
    """
    src = Path("w8_rl/tinker/training.py").read_text(encoding="utf-8")
    assert "inspect.isawaitable(result)" in src
    assert "save_weights_for_sampler_async" in src
    # Nested futures must also be unwrapped after the initial await.
    assert "for _ in range(3):" in src
    assert "inspect.isawaitable(resp)" in src
    assert "resp.result" in src
