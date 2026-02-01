---
id: getting-started/quickstart
title: Quickstart
sidebar_position: 3
---
:::note Docker-only execution
All commands run inside Docker containers. Use the provided scripts.
:::note

## Training with train.sh

The unified training script supports any benchmark family:

```bash
# Train Design2Code
./scripts/train.sh @design2code --num-steps 100

# Train SWE-bench
./scripts/train.sh @swebench --num-steps 100

# Dry run (validate setup without training)
./scripts/train.sh @design2code --policy stub --num-steps 1 --dry-run
```

## SWE-bench Evaluation

Run the command below from the repo root in Docker:
```bash
./scripts/run_all_tasks.sh --task django__django-10914
./scripts/run_all_tasks.sh --limit 5
```

Outputs are written under `/home/ray/app/output/` in the container.

## Next Steps

- Read the Architecture overview: [Architecture Overview](../architecture/overview)
- Run a Design2Code task: [Design2Code Runs](../guides/design2code)
- Review troubleshooting: [Troubleshooting](../operations/troubleshooting)

