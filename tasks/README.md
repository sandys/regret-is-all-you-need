# Task Directory Contract

Each task lives in `tasks/<task_id>/` and is discovered by
`scripts/run_all_tasks.sh`.

Required files:

| File | Purpose |
|------|---------|
| `Dockerfile` | Minimal task container build input. Griddly tasks use a lightweight placeholder container. |
| `metadata.json` | Task metadata, prompt context, game URL, scoring flags, and max-step limits. |
| `griddly.yaml` | Game definition and level data pushed into WootzApp before eval/training. |

Generated 2D Embodied Manipulation With Inventory tasks also include:

| File | Purpose |
|------|---------|
| `source.json` | Original board, generation source, human/model name, and creation timestamp. |

Production checks:

```bash
find tasks -maxdepth 2 -name metadata.json -print0 |
  xargs -0 -n1 python3 -m json.tool >/dev/null

find tasks -maxdepth 2 -name griddly.yaml -print0 |
  xargs -0 -n1 python3 -c 'import sys,yaml; yaml.safe_load(open(sys.argv[1]))'
```

Run one task:

```bash
./scripts/run_all_tasks.sh --task 2D_Embodied_Manipulation_With_Inventory --model gemini-2.5-pro --visible
```

Run a generated 2D Embodied Manipulation With Inventory task:

```bash
./scripts/run_all_tasks.sh --task <generated_task_id> --model gemini-2.5-pro --visible
```
