from pathlib import Path


def test_ray_backed_env_has_cached_executor():
    source = Path("w8_rl/skyrl/env/ray_backed_env.py").read_text()
    assert "_sync_executor" in source, "RayBackedTextEnv must cache executor"


def test_ray_backed_env_run_sync_does_not_create_executor_each_time():
    source = Path("w8_rl/skyrl/env/ray_backed_env.py").read_text()
    run_sync_start = source.find("def _run_sync")
    assert run_sync_start != -1
    run_sync_end = source.find("def _start_task_container", run_sync_start)
    if run_sync_end == -1:
        run_sync_end = len(source)
    run_sync_block = source[run_sync_start:run_sync_end]
    assert "ThreadPoolExecutor()" not in run_sync_block, "Use cached executor instead of per-step"
