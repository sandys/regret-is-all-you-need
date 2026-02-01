---
id: reference/cli
title: CLI and Scripts
sidebar_position: 1
---
:::note Docker-only execution
All commands run inside Docker containers. Use the provided scripts.
:::note

All commands must run in Docker. Use the provided scripts.

## Core scripts

- `./scripts/train.sh` - Unified training script
- `./scripts/run_all_tasks.sh` - SWE-bench evaluation
- `./scripts/run_lint.sh` - Linting

## train.sh

The unified training script for any benchmark family:

```bash
# Using @shortcuts (expands to w8_storage/<name>/)
./scripts/train.sh @design2code --num-steps 100
./scripts/train.sh @swebench --num-steps 100

# Using explicit paths
./scripts/train.sh --task-dir /path/to/tasks --num-steps 100

# Dry run validation
./scripts/train.sh @design2code --policy stub --num-steps 1 --dry-run
```

## run_all_tasks.sh

SWE-bench evaluation:

```bash
./scripts/run_all_tasks.sh --task django__django-10914
./scripts/run_all_tasks.sh --limit 5
./scripts/run_all_tasks.sh --avd-rehydrate
./scripts/run_all_tasks.sh --avd-cold-boot
```

## Next Steps

- Read the Architecture overview: [Architecture Overview](../architecture/overview)
- Run a Design2Code task: [Design2Code Runs](../guides/design2code)
- Review troubleshooting: [Troubleshooting](../operations/troubleshooting)

