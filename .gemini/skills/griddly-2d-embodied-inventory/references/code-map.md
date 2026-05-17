# Code Map

Use this to decide where to inspect or edit.

## Core Files

| Path | Role |
|------|------|
| `w8_rl/griddly/inventory_cli.py` | CLI subcommands: `openai`, `human`, `validate`, `score` |
| `w8_rl/griddly/embodied_inventory_levels.py` | Level generation, task materialization, CDP validation/oracle/metrics orchestration |
| `w8_rl/rewards/chromiumrl.py` | YAML reward extraction and ChromiumRL reward helpers |
| `w8_rl/browser/cdp_client.py` | Python CDP client wrappers for ChromiumRL methods |
| `w8_rl/env/griddly_env.py` | Griddly environment integration for framework eval/training |
| `tasks/2D_Embodied_Manipulation_With_Inventory/griddly.yaml` | Base 2D Embodied Manipulation With Inventory GDY and object/action definitions |
| `tasks/2D_Embodied_Manipulation_With_Inventory/metadata.json` | Base prompt/rules/metadata for policy eval |
| `docker-compose.ray.yml` | Runtime services: Ray, Android/WootzApp, workers |
| `scripts/run_all_tasks.sh` | Main eval/training orchestrator |
| `scripts/griddly_runtime.sh` | Start/stop/status runtime helper |
| `scripts/griddly_doctor.sh` | Setup/CDP preflight helper |
| `EMBODIED_INVENTORY_LEARNABILITY_FLOW.md` | Human-facing learnability runbook |

## Generated Outputs

| Path | Role |
|------|------|
| `tasks/2D_Embodied_Manipulation_With_Inventory/<mode>_<timestamp>` | Generated task folders |
| `generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_generation.json` | Latest OpenAI/human generation manifest |
| `generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json` | Latest learnability score summary |
| `regret_score/<model>/regret_scores.json` | Persistent model-scoped regret scores, merged across scoring runs and ordered for training |
| `oracle_score/oracle_scores.json` | Persistent oracle scores for all tasks seen across scoring runs |
| `output/<task_id>/<timestamp>/trajectory.json` | Eval trajectory |
| `output/<task_id>/<timestamp>/final_screenshot.png` | Eval final screenshot |

## Browser CDP Methods

Python should call browser methods through `CDPClient`; do not reimplement
semantics in Python.

Key methods:

```text
ChromiumRL.validateGridLevel
ChromiumRL.solveGridOracle
ChromiumRL.loadGridRewardRules
ChromiumRL.captureGridState
ChromiumRL.computeGridReward
ChromiumRL.computeLevelMetrics
```

## Editing Rules

- When changing object chars, rewards, or action semantics, edit/read
  `tasks/2D_Embodied_Manipulation_With_Inventory/griddly.yaml` first.
- When adding generated-level logic, keep board character knowledge derived
  from GDY/YAML.
- When adding CDP calls, add Python wrappers in `w8_rl/browser/cdp_client.py`.
- When changing score JSON shape, update
  `tests/lint/test_griddly_embodied_inventory_artifacts.py`.
- When changing generated task validation, update
  `tests/griddly/test_embodied_inventory_levels.py`.
- Keep docs in sync with `README.md` and `EMBODIED_INVENTORY_LEARNABILITY_FLOW.md`.

## Non-Griddly Boundaries

Avoid touching these unless the user explicitly asks for broader framework work:

```text
w8_rl/openenv/
w8_rl/skyrl/
w8_rl/openhands/
scripts/run_design2code_*
docusaurus/docs/compatibility/openenv.md
```

Some shared files, such as `w8_rl/config.py` or `w8_rl/tasks/executor.py`, may
affect Griddly indirectly. Inspect call sites before editing them.
