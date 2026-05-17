# Generated 2D Embodied Inventory Outputs

This directory stores manifests and score summaries created by
`python3 -m w8_rl.griddly.inventory_cli`.

Files:

| Pattern | Meaning |
|---------|---------|
| `generation_*.json` | One generation run: accepted levels and rejected candidates. |
| `latest_generation.json` | Copy of the most recent generation manifest. |
| `*_scores.json` | Score output for a specific eval/scoring run. |
| `latest_scores.json` | Latest sorted score summary. |

Current scoring flow:

1. Validate the generated task through browser CDP.
2. Ask the browser oracle for an action plan.
3. Replay the oracle in the browser to compute oracle reward.
4. Run policy eval through `scripts/run_all_tasks.sh` with Gemini.
5. Compute policy ratio and learnability in the browser.
6. Write sorted JSON, highest learnability first, then lowest regret score.

Generate levels:

```bash
python3 -m w8_rl.griddly.inventory_cli openai --count 3
```

Score levels:

```bash
python3 - <<'PY' > /tmp/2d_embodied_inventory_tasks.txt
import json
from pathlib import Path
data = json.loads(Path("generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_generation.json").read_text())
for item in data["accepted"]:
    print(item["task_id"])
PY

python3 -m w8_rl.griddly.inventory_cli score \
  --task-list-file /tmp/2d_embodied_inventory_tasks.txt \
  --model gemini-2.5-pro \
  --output-json generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
```

The score command reads the CDP host port from `HOST_CDP_PORT` in `.env`.
Every score run also updates `regret_score/<model>/regret_scores.json` and
`oracle_score/oracle_scores.json`. Use `--regret-task-set` with
`scripts/run_all_tasks.sh --tinker` to train on the regret file in exact order;
discarded or unscored rows are skipped.
