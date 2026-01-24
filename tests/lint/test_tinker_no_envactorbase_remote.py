"""
Lint test: Must use EnvActor (Ray actor), NOT EnvActorBase.

EnvActorBase is the non-Ray base class. Calling .remote() on it will crash.
"""

from pathlib import Path
import glob


def test_no_envactorbase_remote():
    """Must use EnvActor (Ray actor), NOT EnvActorBase."""
    for path_str in glob.glob("w8_rl/tinker/**/*.py", recursive=True):
        path = Path(path_str)
        source = path.read_text()

        # Must NOT call .remote() on EnvActorBase
        assert "EnvActorBase.options" not in source, (
            f"{path}: Must not use EnvActorBase.options (use EnvActor)"
        )
        assert "EnvActorBase.remote" not in source, (
            f"{path}: Must not use EnvActorBase.remote (use EnvActor)"
        )

        # If importing EnvActor, should import from env_actor module
        if "from w8_rl.rollout.env_actor import" in source:
            assert "EnvActor" in source, (
                f"{path}: Should import EnvActor from w8_rl.rollout.env_actor"
            )
