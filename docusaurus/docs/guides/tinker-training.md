---
id: guides/tinker-training
title: Tinker RL Training
sidebar_position: 3
---
:::note Docker-only execution
All commands run inside Docker containers. Use the provided scripts.
:::note

Tinker training performs real gradient updates using GRPO-style group rollouts.
All training runs inside `griddly-ray-worker-tinker` and use EnvActor + emulator rewards.

## 1) Quick sanity run

Run the command below from the repo root in Docker:
```bash
./scripts/train.sh @design2code \
  --limit 2 \
  --group-size 2 \
  --groups-per-batch 1 \
  --num-steps 1 \
  --max-tokens 1024 \
  --policy stub \
  --dry-run
```

## 2) Budgeted training template

Run the command below from the repo root in Docker:
```bash
./scripts/train.sh @design2code \
  --limit 12 \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --learning-rate 4e-5 \
  --lora-rank 32 \
  --group-size 4 \
  --groups-per-batch 2 \
  --max-tokens 4096 \
  --num-steps 10
```

## Outputs

- `/home/ray/app/output/training/` (metrics, checkpoints)
- `/home/ray/app/output/training/training_summary.json`

## Tokenizer cache

Use a persistent cache to avoid repeated downloads:

```bash
export HF_HOME=/home/ray/.cache/huggingface
```

If `HF_HUB_ENABLE_HF_TRANSFER=1` is set, `hf_transfer` must be installed. Otherwise unset the flag.

## Next Steps

- Read the Architecture overview: [Architecture Overview](../architecture/overview)
- Run a Design2Code task: [Design2Code Runs](../guides/design2code)
- Review troubleshooting: [Troubleshooting](../operations/troubleshooting)
