"""
Static lints for SkyRL stub runner ground-truth handling.

These prevent a runtime crash where GroundTruthMetrics (a dataclass) is
treated like a dict and accessed via .get(...).
"""

from pathlib import Path


def test_stub_runner_handles_ground_truth_dataclass() -> None:
    """
    The stub runner must normalize dataclass ground_truth signals to dicts.

    This guards against:
    - AttributeError: 'GroundTruthMetrics' object has no attribute 'get'
    """
    source = Path("w8_rl/skyrl/stub_runner.py").read_text()

    assert "is_dataclass" in source, (
        "stub_runner.py must detect dataclass ground_truth values"
    )
    assert "asdict(" in source, (
        "stub_runner.py must convert dataclass ground_truth to dict via asdict"
    )
