from pathlib import Path

from w8_rl.griddly.cookmepasta_levels import (
    infer_board_constraints_from_yaml,
    load_skills_text,
    normalize_board,
    validate_board_rows,
)


BASE_YAML = Path("tasks/griddly_cookmepasta/griddly.yaml")


def test_cookmepasta_constraints_are_inferred_from_yaml():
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
