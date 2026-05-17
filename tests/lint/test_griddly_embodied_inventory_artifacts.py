import json
from pathlib import Path


SCORE_DIR = Path("generated_tasks/2D_Embodied_Manipulation_With_Inventory")


def _score_files() -> list[Path]:
    if not SCORE_DIR.exists():
        return []
    return sorted(path for path in SCORE_DIR.glob("*.json") if "scores" in path.name)


def _regret_files() -> list[Path]:
    root = Path("regret_score")
    if not root.exists():
        return []
    return sorted(root.glob("*/regret_scores.json"))


def _oracle_files() -> list[Path]:
    root = Path("oracle_score")
    if not root.exists():
        return []
    return sorted(root.glob("oracle_scores.json"))


def test_generated_score_files_keep_successful_results_compact():
    violations = []

    for path in _score_files():
        data = json.loads(path.read_text())
        for index, result in enumerate(data.get("results", [])):
            if result.get("returncode") == 0:
                for key in ("stdout_tail", "stderr_tail"):
                    if key in result:
                        violations.append(f"{path}:{index} successful result includes {key}")

    assert not violations, "\n".join(violations)


def test_generated_score_files_have_learnability_for_scored_levels():
    violations = []

    for path in _score_files():
        data = json.loads(path.read_text())
        for index, result in enumerate(data.get("results", [])):
            if result.get("discarded"):
                continue
            learnability = result.get("learnability")
            if not isinstance(learnability, (int, float)):
                violations.append(f"{path}:{index} missing numeric learnability")
                continue
            if not 0 <= float(learnability) <= 1:
                violations.append(f"{path}:{index} learnability out of range: {learnability}")

    assert not violations, "\n".join(violations)


def _training_priority_key(result: dict) -> tuple:
    return (
        result.get("learnability") is None,
        -float(result.get("learnability")) if result.get("learnability") is not None else float("inf"),
        result.get("regret_score") is None,
        result.get("regret_score") if result.get("regret_score") is not None else float("inf"),
        result.get("task_id", ""),
    )


def test_latest_scores_are_sorted_by_training_priority_with_unscored_last():
    latest = SCORE_DIR / "latest_scores.json"
    if not latest.exists():
        return

    results = json.loads(latest.read_text()).get("results", [])
    sort_keys = [_training_priority_key(result) for result in results]

    assert sort_keys == sorted(sort_keys)


def test_persistent_regret_score_files_are_sorted_by_training_priority_with_unscored_last():
    for path in _regret_files():
        results = json.loads(path.read_text()).get("results", [])
        sort_keys = [_training_priority_key(result) for result in results]

        assert sort_keys == sorted(sort_keys), str(path)


def test_persistent_oracle_score_file_has_task_ids():
    for path in _oracle_files():
        results = json.loads(path.read_text()).get("results", [])
        missing = [index for index, result in enumerate(results) if not result.get("task_id")]
        assert not missing, f"{path} missing task_id rows: {missing}"
