# Generated Levels And Learnability

Use this for OpenAI/human 2D Embodied Manipulation With Inventory generation and scoring.

## Commands

Generate OpenAI levels:

```bash
python3 -m w8_rl.griddly.inventory_cli openai --count 10
```

The OpenAI command resolves its model from `OPENAI_MODEL` in `.env` unless
`--model` is passed. It logs the provider, model, requested count, task root,
manifest directory, and every accepted/rejected task.

Generate one human level:

```bash
python3 -m w8_rl.griddly.inventory_cli human \
  --name human_easy_1 \
  --description "Simple push-line level" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Validate one generated task:

```bash
python3 -m w8_rl.griddly.inventory_cli validate \
  --task-dir "tasks/2D_Embodied_Manipulation_With_Inventory/human_<timestamp>"
```

Score tasks:

```bash
KEEP_STACK=1 \
python3 -m w8_rl.griddly.inventory_cli score \
  --task-list-file /tmp/2d_embodied_inventory_tasks.txt \
  --model gemini-2.5-pro \
  --output-json generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
```

Every scoring call also updates the model-scoped regret file:

```text
regret_score/gemini-2.5-pro/regret_scores.json
oracle_score/oracle_scores.json
```

That file is cumulative for the policy model. If the same model scores tasks in
two separate runs, the new task rows are merged with existing rows and repeated
task IDs are replaced with the latest result. It is also the training-order file:
highest `learnability` first, then lowest `regret_score`, with unscored rows
last.
The oracle score file is shared across models and keeps the latest browser-CDP
oracle replay score for every task seen across scoring runs.

## Human Board Rules

Boards are currently shaped like the base 2D Embodied Manipulation With Inventory GDY:

- 7 rows
- 14 characters per row
- border walls `w`
- exactly one avatar `A`
- at least one raw pasta `p`
- at least one boiling water `b`
- at least one tomato `o`
- at least one tuna `t`

Useful characters:

```text
A avatar
. floor
w wall
p raw pasta
b boiling water
o tomato
t tuna
k key
l lock
```

Do not hardcode this list in code. It is guidance for manual board authoring.
Code must infer characters from `griddly.yaml`.

## Scoring Pipeline

For each generated task:

1. `ChromiumRL.validateGridLevel` checks grid shape, avatar count, and unknown
   cells through browser CDP.
2. `ChromiumRL.solveGridOracle` asks the browser-side planner for actions.
3. If validation/oracle fails, mark `discarded: true` and skip policy eval.
4. `ChromiumRL.computeGridReward` replays oracle actions in the browser and
   sums oracle reward.
5. `scripts/run_all_tasks.sh --task <task_id> --model gemini-2.5-pro` runs
   Gemini policy eval through Docker/Ray/Android.
6. `ChromiumRL.computeLevelMetrics` computes:

```text
policy_ratio = clip(policy_reward / oracle_reward, 0, 1)
learnability = 4 * policy_ratio * (1 - policy_ratio)
regret_score = oracle_reward - policy_reward
```

## Output JSON

Final path:

```text
generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
regret_score/<model>/regret_scores.json
oracle_score/oracle_scores.json
```

Important fields:

| Field | Meaning |
|-------|---------|
| `task_id` | Task path relative to `tasks/` |
| `discarded` | Validation/oracle failed; policy eval skipped |
| `oracle_reward` | Browser CDP oracle replay reward |
| `policy_reward` | Gemini eval reward parsed from eval output |
| `regret_score` | Oracle reward minus policy reward |
| `policy_ratio` | Normalized policy reward |
| `learnability` | PLR-style learnability score |
| `training_rank` | Rank in the persistent training-order file |
| `validation` | Browser validation details |
| `oracle_plan` | Browser oracle planner result |
| `oracle` | Browser replay result |

Sort order is highest `learnability` first, then lowest `regret_score`, with
unscored rows last. Rows marked `discarded` or missing `learnability` are
skipped by training. Train on that exact order with:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --regret-task-set regret_score/gemini-2.5-pro/regret_scores.json \
  --model Qwen/Qwen3-4B-Instruct-2507
```

## Common Mistakes

- Do not score before starting `griddly_runtime.sh start`.
- Do not pass CDP ports on the CLI; scoring reads `HOST_CDP_PORT` from `.env`.
- Do not include old generated tasks accidentally. Use a task list file.
- Do not treat structural validity as solvability. Oracle failure means discard.
