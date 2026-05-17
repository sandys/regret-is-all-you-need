import json
from pathlib import Path


SCORE_DIR = Path("generated_tasks/cookmepasta")


def _score_files() -> list[Path]:
    if not SCORE_DIR.exists():
        return []
    return sorted(path for path in SCORE_DIR.glob("*.json") if "scores" in path.name)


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


def test_latest_scores_are_sorted_by_learnability_with_unscored_last():
    latest = SCORE_DIR / "latest_scores.json"
    if not latest.exists():
        return

    results = json.loads(latest.read_text()).get("results", [])
    sort_keys = [
        (
            result.get("learnability") is None,
            result.get("learnability") if result.get("learnability") is not None else float("inf"),
        )
        for result in results
    ]

    assert sort_keys == sorted(sort_keys)
