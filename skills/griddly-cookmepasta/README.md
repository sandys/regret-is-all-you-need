# Griddly CookMePasta Skill Docs

This folder documents the generated CookMePasta curriculum pipeline in this
repository.

The short version:

```text
OpenAI generated board OR human board
  -> task folder
  -> browser CDP validation
  -> browser CDP oracle solve
  -> Gemini eval through scripts/run_all_tasks.sh
  -> browser CDP reward replay
  -> browser CDP learnability metrics
  -> sorted score JSON
```

## What To Read First

| Need | Read |
|------|------|
| Fast command reference | `SKILL.md` |
| Big picture architecture | `architecture.md` |
| How OpenAI/human boards should be designed | `level-generation.md` |
| What generated task folders contain | `task-format.md` |
| How oracle, reward, and learnability work | `browser-oracle-and-rewards.md` |
| Exact commands to build/run/score | `workflows.md` |
| Why something failed | `troubleshooting.md` |
| What every Markdown file means | `docs-guide.md` |

## Current Source Of Truth

The browser is the authority for scoring generated levels.

Browser CDP computes:

- structural level validation
- oracle action planning
- oracle replay reward
- policy ratio
- learnability

Python creates tasks, calls CDP, runs Gemini eval, parses logs, and writes the
final JSON. Python should not replace browser-side oracle or reward semantics.

## Main Commands

Generate OpenAI tasks:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli openai \
  --count 3 \
  --model "${OPENAI_MODEL:-gpt-4.1-mini}"
```

Generate one human task:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli human \
  --name easy_push_line \
  --description "Short solvable board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Validate through browser CDP:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli validate \
  --task-dir tasks/<task_id> \
  --cdp-url ws://localhost:49224
```

Score with Gemini plus browser CDP metrics:

Make sure the visible runtime is already up and CDP is reachable before this
command; scoring validates and solves through browser CDP before it launches
Gemini eval.

```bash
python3 -m w8_rl.griddly.cookmepasta_cli score \
  --task-id <task_id> \
  --model gemini-2.5-pro \
  --cdp-url ws://localhost:49224 \
  --output-json generated_tasks/cookmepasta/latest_scores.json
```

## Current Local Ports

Recent local runs used:

```text
Visible noVNC: http://localhost:6081
CDP:           ws://localhost:49224
Ray dashboard: http://localhost:8275
```

Always confirm the actual ports before a run if the stack was restarted with
different environment variables.

## Important Failure Meaning

`oracle_planner_failed` means:

- the board passed structural validation, but
- browser oracle could not find a solution that creates complete meal `m`.

That task should be discarded before policy scoring.

This is expected for some OpenAI-generated boards. Structural validity is not
the same as solvability.

## Files Outside This Folder

Important implementation files:

```text
w8_rl/griddly/cookmepasta_cli.py
w8_rl/griddly/cookmepasta_levels.py
w8_rl/browser/cdp_client.py
w8_rl/rewards/chromiumrl.py
tasks/griddly_cookmepasta/griddly.yaml
tasks/griddly_cookmepasta/metadata.json
scripts/run_all_tasks.sh
```

Browser CDP implementation:

```text
/data/kritagya/wootzapp-cdp/chromium/src/third_party/blink/public/devtools_protocol/browser_protocol.pdl
/data/kritagya/wootzapp-cdp/chromium/src/third_party/blink/renderer/core/inspector/inspector_chromiumrl_agent.cc
/data/kritagya/wootzapp-cdp/chromium/src/third_party/blink/renderer/core/inspector/inspector_chromiumrl_agent.h
```

Reference skill layout used while creating these docs:

```text
/data/kritagya/lastest_zip/SWE_RL/skills/w8-rl
```
