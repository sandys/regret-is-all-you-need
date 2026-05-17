# Generated CookMePasta Outputs

This directory stores manifests and score summaries created by
`python3 -m w8_rl.griddly.cookmepasta_cli`.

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
3. Run policy eval through `scripts/run_all_tasks.sh` with Gemini.
4. Replay the oracle in the browser to compute oracle reward.
5. Compute policy ratio and learnability in the browser.
6. Write sorted JSON, ascending by learnability.

Generate levels:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli openai --count 3
```

Score levels:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli score \
  --task-id <task_id> \
  --model gemini-2.5-pro \
  --cdp-url ws://localhost:49224 \
  --output-json generated_tasks/cookmepasta/latest_scores.json
```
