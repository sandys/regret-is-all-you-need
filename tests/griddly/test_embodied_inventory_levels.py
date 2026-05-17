import json
from pathlib import Path

from w8_rl.griddly.embodied_inventory_cli import (
    compute_regret_score,
    model_dir_name,
    sorted_by_regret,
    update_oracle_score_file,
    update_regret_score_file,
)
from w8_rl.griddly.embodied_inventory_levels import (
    TASK_FAMILY_NAME,
    infer_board_constraints_from_yaml,
    load_skills_text,
    normalize_board,
    task_category_for_source,
    task_key_for_dir,
    validate_board_rows,
)
from scripts.train_griddly_tinker import load_regret_task_order, select_tasks_in_order


BASE_YAML = Path("tasks/2D_Embodied_Manipulation_With_Inventory/griddly.yaml")


def test_2d_embodied_inventory_constraints_are_inferred_from_yaml():
    constraints = infer_board_constraints_from_yaml(BASE_YAML)

    assert constraints["avatar_char"] == "A"
    assert constraints["object_chars"]["raw_pasta"] == "p"
    assert constraints["object_chars"]["boiling_water"] == "b"
    assert constraints["object_chars"]["tomato"] == "o"
    assert constraints["object_chars"]["tuna"] == "t"
    assert constraints["required_initial_chars"] == {
        "b": "boiling_water",
        "o": "tomato",
        "p": "raw_pasta",
        "t": "tuna",
    }


def test_generated_board_validation_uses_yaml_constraints():
    constraints = infer_board_constraints_from_yaml(BASE_YAML)
    rows = normalize_board(
        "wwwwwwwwwwwwww\n"
        "wA.pb.ot.....w\n"
        "w............w\n"
        "w............w\n"
        "w............w\n"
        "w............w\n"
        "wwwwwwwwwwwwww"
    )

    assert validate_board_rows(
        rows,
        constraints["allowed_chars"],
        avatar_char=constraints["avatar_char"],
        required_initial_chars=constraints["required_initial_chars"],
    ) == []

    missing_tomato = [row.replace("o", ".", 1) for row in rows]
    issues = validate_board_rows(
        missing_tomato,
        constraints["allowed_chars"],
        avatar_char=constraints["avatar_char"],
        required_initial_chars=constraints["required_initial_chars"],
    )
    assert any("tomato" in issue for issue in issues)


def test_openai_skill_prompt_is_built_from_yaml_characters():
    prompt = load_skills_text()

    assert "p raw pasta" in prompt
    assert "b boiling water" in prompt
    assert "o tomato" in prompt
    assert "t tuna" in prompt
    assert "x wrong place" in prompt


def test_generated_2d_embodied_inventory_tasks_use_category_folder():
    human_category = task_category_for_source("human")
    ai_category = task_category_for_source("openai")

    assert human_category == TASK_FAMILY_NAME
    assert ai_category == TASK_FAMILY_NAME
    assert task_key_for_dir(Path("tasks") / human_category / "human_20260517_120000") == (
        f"{human_category}/human_20260517_120000"
    )


def test_regret_score_helpers_are_model_scoped_and_sorted(tmp_path):
    assert model_dir_name("Qwen/Qwen3-4B Instruct") == "Qwen_Qwen3-4B_Instruct"
    assert compute_regret_score(10, 3.5) == 6.5
    assert sorted_by_regret([
        {"task_id": "b", "learnability": 0.5, "regret_score": 4.0},
        {"task_id": "c", "learnability": None, "regret_score": None},
        {"task_id": "a", "learnability": 0.9, "regret_score": 1.0},
    ]) == [
        {"task_id": "a", "learnability": 0.9, "regret_score": 1.0},
        {"task_id": "b", "learnability": 0.5, "regret_score": 4.0},
        {"task_id": "c", "learnability": None, "regret_score": None},
    ]

    first = update_regret_score_file(
        [
            {
                "task_id": "task_b",
                "regret_score": 5.0,
                "learnability": 0.2,
                "oracle_reward": 10.0,
                "policy_reward": 5.0,
            }
        ],
        model="Qwen/Qwen3-4B Instruct",
        provider="test",
        algorithm="regret-test",
        root_dir=tmp_path,
        filename="regret_scores.json",
    )
    second = update_regret_score_file(
        [
            {
                "task_id": "task_a",
                "regret_score": 1.0,
                "learnability": 0.8,
                "oracle_reward": 10.0,
                "policy_reward": 9.0,
            }
        ],
        model="Qwen/Qwen3-4B Instruct",
        provider="test",
        algorithm="regret-test",
        root_dir=tmp_path,
        filename="regret_scores.json",
    )

    assert first == second
    data = json.loads(second.read_text())
    assert [item["task_id"] for item in data["results"]] == ["task_a", "task_b"]
    assert [item["training_rank"] for item in data["results"]] == [1, 2]


def test_oracle_score_file_merges_all_seen_tasks(tmp_path):
    first = update_oracle_score_file(
        [{"task_id": "task_b", "oracle_reward": 3.0}],
        root_dir=tmp_path,
        filename="oracle_scores.json",
    )
    second = update_oracle_score_file(
        [{"task_id": "task_a", "oracle_reward": 1.0}],
        root_dir=tmp_path,
        filename="oracle_scores.json",
    )

    assert first == second
    data = json.loads(second.read_text())
    assert [item["task_id"] for item in data["results"]] == ["task_a", "task_b"]
    assert [item["oracle_score"] for item in data["results"]] == [1.0, 3.0]


def test_regret_task_set_loader_preserves_training_order(tmp_path):
    path = tmp_path / "regret_scores.json"
    path.write_text(json.dumps({
        "results": [
            {"task_id": "task_b", "learnability": 0.9, "discarded": False},
            {"task_id": "task_a", "learnability": 0.7, "discarded": False},
            {"task_id": "task_c", "learnability": None, "discarded": True},
        ]
    }))

    ordered_ids = load_regret_task_order(str(path))
    assert ordered_ids == ["task_b", "task_a"]

    selected, missing = select_tasks_in_order(
        [
            {"instance_id": "task_a"},
            {"instance_id": "task_b"},
        ],
        ordered_ids,
    )
    assert [task["instance_id"] for task in selected] == ["task_b", "task_a"]
    assert missing == []
