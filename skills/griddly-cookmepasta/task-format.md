# Generated CookMePasta Task Format

## Directory Layout

Generated tasks are normal W8-RL task directories:

```text
tasks/
  griddly_cookmepasta/
    griddly.yaml
    metadata.json
    ...
  cookmepasta_openai_<timestamp>_<sequence>_<slug>/
    griddly.yaml
    metadata.json
    source.json
    ...
  cookmepasta_human_<timestamp>_<sequence>_<slug>/
    griddly.yaml
    metadata.json
    source.json
    ...
```

The base task is copied, then the generated level replaces
`Environment.Levels`.

## `griddly.yaml`

`griddly.yaml` contains:

- CookMePasta rules.
- Object definitions and map characters.
- Reward commands.
- Termination conditions.
- One generated level in `Environment.Levels`.

Generated tasks should not edit the mechanics. They should only replace the
level string.

## `metadata.json`

Generated metadata inherits from `tasks/griddly_cookmepasta/metadata.json` and
updates:

```json
{
  "instance_id": "cookmepasta_openai_...",
  "generated_from": "griddly_cookmepasta",
  "generation_source": "openai",
  "level_description": "...",
  "problem_statement": "Play the generated Cook Me Pasta level. Create the complete meal by pushing ingredients together in the right order."
}
```

Important metadata fields:

| Field | Meaning |
|-------|---------|
| `instance_id` | Task id used by eval commands |
| `task_type` | Must remain `griddly` |
| `game_name` | `cookmepasta` |
| `game_url` | `wootzapp://wootz-griddly` |
| `game_config_path` | Android path where YAML is pushed |
| `use_grid_rewards` | Enables grid reward collection |
| `win_chars` | Characters counted as terminal success, normally `m` |
| `traversable_chars` | Cells the avatar can walk onto, normally `.` and `k` |
| `blocking_chars` | Cells that block movement or pushing, normally `w` and `l` |

## `source.json`

Every generated task includes source provenance:

```json
{
  "task_id": "cookmepasta_human_...",
  "source": "human",
  "name": "easy_push_line",
  "description": "Short solvable board",
  "board": "wwwwwwwwwwwwww\nwA.pb.ot.....w\n...",
  "created_at": 1779018441
}
```

Use this file for debugging generated-board behavior.

## Generation Manifests

Generation manifests are written under:

```text
generated_tasks/cookmepasta/
```

Important files:

| File | Role |
|------|------|
| `generation_<timestamp>.json` | One generation run |
| `latest_generation.json` | Most recent generation manifest |
| `latest_scores.json` | Most recent scoring results |
| `full_pipeline_scores_<timestamp>.json` | Full scoring run output |

## Score JSON Contract

Scoring writes:

```json
{
  "results": [
    {
      "task_id": "cookmepasta_human_...",
      "discarded": false,
      "returncode": 0,
      "oracle_reward": 25.0,
      "policy_reward": 25.0,
      "policy_ratio": 1,
      "learnability": 0,
      "validation": {},
      "oracle": {},
      "oracle_plan": {},
      "metrics": {},
      "stdout_tail": "...",
      "stderr_tail": "..."
    }
  ]
}
```

Results are sorted by learnability ascending. Discarded or unscored items sort
after scored items.

## Discarded Task Contract

A task can be discarded before Gemini evaluation:

```json
{
  "task_id": "cookmepasta_openai_...",
  "discarded": true,
  "validation": {
    "valid": true
  },
  "oracle_plan": {
    "valid": false,
    "info": {
      "reason": "oracle_planner_failed"
    }
  }
}
```

This means the board may be structurally valid but not usable for curriculum
scoring because no browser oracle solution exists.
