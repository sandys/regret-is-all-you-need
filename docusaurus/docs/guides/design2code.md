---
id: guides/design2code
title: Design2Code Runs
sidebar_position: 1
---
:::note Docker-only execution
All commands run inside Docker containers. Use the provided scripts.
:::note

Design2Code tasks are HTML generation tasks evaluated in the emulator browser.
All reward paths use **EnvActor + ChromiumRL**, and **Design2Code requires a SUBMIT action**.

## Required action format

Design2Code expects HTML submission:

```json
{"type": "submit", "content": "<html>...</html>"}
```

SkyRL and Tinker wrap this as:

```text
<action>{"type":"submit","content":"..."}</action>
```

OpenEnv sends the structured action fields directly.

## Training Design2Code

Use the unified training script:

```bash
# Dry run (validate setup)
./scripts/train.sh @design2code --policy stub --num-steps 1 --dry-run

# Real training
./scripts/train.sh @design2code \
  --limit 12 \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --group-size 4 \
  --groups-per-batch 2 \
  --max-tokens 4096 \
  --num-steps 10
```

Outputs:
- `/home/ray/app/output/training/metrics.jsonl`
- `/home/ray/app/output/training/training_summary.json`

## Reward bundle

For each episode, the reward bundle includes:
- visual similarity
- ChromiumRL metrics
- semantic metrics (when available)
- ground-truth metrics (Design2Code evaluator)
- combined score

Reward curves are written as `*.steps.jsonl` and `*.steps.csv`.

## Next Steps

- Read the Architecture overview: [Architecture Overview](../architecture/overview)
- Review troubleshooting: [Troubleshooting](../operations/troubleshooting)
