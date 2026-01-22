from pathlib import Path


def test_openenv_runner_inits_ray_before_thread():
    """Ray init should happen in main thread before starting server thread."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.py"
    source = path.read_text()

    init_idx = source.find("ray.init")
    thread_idx = source.find("threading.Thread")
    assert init_idx != -1, "run_design2code_openenv.py must call ray.init"
    assert thread_idx != -1, "run_design2code_openenv.py must start server thread"
    assert init_idx < thread_idx, (
        "ray.init should occur before starting the server thread"
    )
