from pathlib import Path


def test_cleanup_drains_dispatcher_before_stop():
    source = Path("w8_rl/rollout/env_actor.py").read_text()
    cleanup_start = source.find("async def cleanup")
    assert cleanup_start != -1, "cleanup() not found"
    cleanup_end = source.find("def start(", cleanup_start)
    if cleanup_end == -1:
        cleanup_end = len(source)
    cleanup_block = source[cleanup_start:cleanup_end]

    drain_idx = cleanup_block.find("drain(")
    stop_idx = cleanup_block.find(".stop(")

    assert drain_idx != -1, "cleanup() must drain dispatcher before stop"
    assert stop_idx != -1, "cleanup() must stop dispatcher"
    assert drain_idx < stop_idx, "cleanup() must drain dispatcher before stop"
