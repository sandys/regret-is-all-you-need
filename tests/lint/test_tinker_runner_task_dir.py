from pathlib import Path


def test_tinker_runner_supports_task_dir_without_instance_id() -> None:
    script = Path("scripts/run_design2code_tinker.sh").read_text()

    assert "HAS_TASK_DIR" in script
    assert "--task-dir" in script
    assert "${INSTANCE_ID:+--instance-id" in script
