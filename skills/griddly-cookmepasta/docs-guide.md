# Markdown File Guide

This file explains what each Markdown document in this folder is for.

Use it when you want to know where a detail belongs before editing the docs.

## `SKILL.md`

Purpose:

- compact operator entrypoint
- fast rules for an agent or developer
- common commands without long explanations

Use it when:

- you need a quick reminder of the flow
- you need the command surface
- you are running generation, validation, or scoring

Do not put long debugging narratives here. Link to the detailed files instead.

## `README.md`

Purpose:

- human-facing index
- easy explanation of the whole folder
- quick start for someone new to this pipeline

Use it when:

- someone asks "what is this folder?"
- someone wants the shortest explanation of the current system
- someone needs links to the right detailed file

`README.md` is for humans. `SKILL.md` remains the skill entrypoint.

## `architecture.md`

Purpose:

- explain the components
- show how data moves from generated board to final score
- document which code files own which stage

Use it when:

- you are changing the pipeline shape
- you need to understand where OpenAI, human input, CDP, Gemini, and Docker fit
- you are debugging the boundary between Python orchestration and browser CDP

Keep this focused on structure, not step-by-step commands.

## `level-generation.md`

Purpose:

- explain what a valid CookMePasta board looks like
- describe good and bad generated board patterns
- document OpenAI and human generation requirements

Use it when:

- OpenAI creates unsolvable boards
- you want to improve the prompt
- a human wants to design a board manually
- local structural validation rejects a board

This file should contain game-design guidance, not Docker commands.

## `task-format.md`

Purpose:

- explain generated task folders
- document `griddly.yaml`, `metadata.json`, `source.json`
- document generation and score manifest files

Use it when:

- a task folder looks wrong
- generated metadata is missing fields
- score JSON fields need explanation
- a new consumer will read `generated_tasks/cookmepasta/*.json`

Keep file contracts here. Keep runtime behavior in `architecture.md` or
`browser-oracle-and-rewards.md`.

## `browser-oracle-and-rewards.md`

Purpose:

- explain browser CDP commands
- explain the browser oracle algorithm
- explain reward replay
- explain policy ratio and learnability

Use it when:

- debugging `ChromiumRL.solveGridOracle`
- debugging `oracle_planner_failed`
- checking whether learnability is computed inside browser CDP
- explaining why browser, not Python, owns oracle and metrics

This is the most important technical reference for scoring correctness.

## `workflows.md`

Purpose:

- provide runnable command recipes
- document build, copy, Docker, start, validate, score, inspect, and stop flows
- record commonly used port mappings

Use it when:

- you need to run the pipeline end to end
- Chromium CDP changed and the browser must be rebuilt
- Docker must be rebuilt with the current APK
- you need exact commands for a visible run

Commands here should be copy-paste friendly.

## `troubleshooting.md`

Purpose:

- explain common failures and fixes
- preserve concrete symptoms and likely causes
- guide clean resets

Use it when:

- noVNC shows the wrong page
- CDP is down
- a task is discarded
- Gemini reward is missing
- Docker uses an old APK
- ports conflict

Add new failure modes here after debugging them once.

## Where New Content Should Go

| New content | Put it in |
|-------------|-----------|
| One-line rule or command | `SKILL.md` |
| Human overview | `README.md` |
| Component/data-flow explanation | `architecture.md` |
| Prompt or board design rule | `level-generation.md` |
| JSON/YAML/file contract | `task-format.md` |
| CDP oracle/reward/learnability detail | `browser-oracle-and-rewards.md` |
| Runnable command sequence | `workflows.md` |
| Error symptom and fix | `troubleshooting.md` |

## Maintenance Rules

1. Keep `SKILL.md` short.
2. Keep commands in `workflows.md` current with real CLI behavior.
3. Keep browser-source details in `browser-oracle-and-rewards.md`.
4. Keep user-facing explanation in `README.md`.
5. When implementation changes, update the doc that owns that layer.
