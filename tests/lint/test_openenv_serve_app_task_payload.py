from pathlib import Path


def test_serve_app_includes_reference_image():
    """serve_app should include reference_image in task_payload when available."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"
    source = path.read_text()

    assert "reference_image" in source, (
        "serve_app must add reference_image to task_payload for Design2Code"
    )
