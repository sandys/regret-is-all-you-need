# Curriculum Training Modes for Griddly RL

This system supports **4 flexible training modes** for different curriculum strategies.

Current production entrypoint:

```bash
./scripts/run_all_tasks.sh --tinker --task 2D_Embodied_Manipulation_With_Inventory --curriculum single_progressive
```

The current Docker services use `griddly-*` names. See `README.md` for build,
emulator, snapshot, eval, and training flow.

---

## 🎯 Mode 1: Single Game Progressive (Level-by-Level)

**Use case**: Deep mastery of one game, progressive difficulty

```bash
# Train on labyrinth only, advancing through levels
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --policy stub \
  --curriculum single_progressive \
  --iterations-per-stage 5 \
  --max-levels 5 \
  --lr-decay 0.95
```

**What happens**:
```
Stage 0: griddly_labyrinth Level 0 → 5 iterations, LR=4e-5, max_steps=20
Stage 1: griddly_labyrinth Level 1 → 5 iterations, LR=3.8e-5, max_steps=30
Stage 2: griddly_labyrinth Level 2 → 5 iterations, LR=3.6e-5, max_steps=40
Stage 3: griddly_labyrinth Level 3 → 5 iterations, LR=3.4e-5, max_steps=50
Stage 4: griddly_labyrinth Level 4 → 5 iterations, LR=3.2e-5, max_steps=60
```

**Total**: 25 iterations, hyperparameters tuned per level

---

## 🎮 Mode 2: Multi-Game Level Locked

**Use case**: Learn level 0 across many games, then level 1, etc.

```bash
# Train on multiple games, same level each stage
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum multi_level_locked \
  --iterations-per-stage 10 \
  --max-levels 3
```

**What happens**:
```
Stage 0: [labyrinth, zelda, sokoban, ...] Level 0 → 10 iter, LR=4e-5
Stage 1: [labyrinth, zelda, sokoban, ...] Level 1 → 10 iter, LR=3.8e-5
Stage 2: [labyrinth, zelda, sokoban, ...] Level 2 → 10 iter, LR=3.6e-5
```

**Total**: 30 iterations across all 32 games

---

## 🌍 Mode 3: Full Curriculum (All Games × All Levels)

**Use case**: Comprehensive training, general game-playing agent

```bash
# Train on everything, progressively
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum full \
  --iterations-per-stage 5 \
  --max-levels 5 \
  --max-steps-increase 10
```

**What happens**:
```
Stage 0: All 32 games, Level 0 → 5 iter, LR=4e-5, max_steps=20
Stage 1: All 32 games, Level 1 → 5 iter, LR=3.8e-5, max_steps=30
Stage 2: All 32 games, Level 2 → 5 iter, LR=3.6e-5, max_steps=40
Stage 3: All 32 games, Level 3 → 5 iter, LR=3.4e-5, max_steps=50
Stage 4: All 32 games, Level 4 → 5 iter, LR=3.2e-5, max_steps=60
Stage 5: All 32 games, ALL levels → 10 iter, LR=3.0e-5, max_steps=70 (final mix)
```

**Total**: 35 iterations, maximum generalization

---

## 🎲 Mode 4: Random Baseline (No Curriculum)

**Use case**: Baseline comparison, no structured curriculum

```bash
# Standard random sampling
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum random \
  --iterations-per-stage 25
```

**What happens**:
```
Stage 0: All games, all levels, random sampling → 25 iterations
```

**Total**: 25 iterations, no hyperparameter adaptation

---

## ⚙️ Hyperparameter Adaptation

### Learning Rate Decay
- **Default**: Starts at `4e-5`, decays by `0.95` each stage
- **Customize**: `--learning-rate 5e-5 --lr-decay 0.9`

### Group Size Progression
- **Default**: Fixed at `2` games per task
- **Customize**: Add `--group-size-increase 1` to curriculum.py

### Max Steps Increase
- **Default**: Starts at `20`, increases by `10` each stage
- **Customize**: `--max-steps 30 --max-steps-increase 15`

---

## 📊 Example Workflows

### Workflow 1: Master Labyrinth
```bash
# Deep training on one game
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --curriculum single_progressive \
  --iterations-per-stage 10 \
  --max-levels 5
```

**Result**: Model becomes expert at labyrinth navigation across 5 levels

---

### Workflow 2: Quick Exploration
```bash
# Try first level of many games
./scripts/run_all_tasks.sh \
  --tinker \
  --curriculum multi_level_locked \
  --max-levels 1 \
  --iterations-per-stage 3
```

**Result**: Fast survey of game variety, identify interesting tasks

---

### Workflow 3: Production Training
```bash
# Full curriculum for general agent
./scripts/run_all_tasks.sh \
  --tinker \
  --curriculum full \
  --iterations-per-stage 20 \
  --max-levels 5 \
  --lr-decay 0.98
```

**Result**: General-purpose Griddly agent, 120 iterations total

---

## 🔍 Monitoring Progress

All modes save detailed metrics:

```bash
# View curriculum schedule
cat output/griddly_train/curriculum_schedule.json

# Track metrics
tail -f output/griddly_train/metrics.jsonl
```

**Metrics include**:
- `stage_id`: Which curriculum stage
- `stage_level`: Which game level (if locked)
- `global_step`: Overall iteration count
- `reward/mean`: Average performance
- `loss`: Training loss
- `lr`: Current learning rate

---

## 🚀 Quick Start

**No curriculum** (current behavior):
```bash
./scripts/run_all_tasks.sh --tinker --task griddly_labyrinth
```

**With curriculum**:
```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --curriculum single_progressive \
  --iterations-per-stage 5
```

The curriculum system automatically:
- ✅ Manages level progression
- ✅ Adapts hyperparameters per stage
- ✅ Tracks global progress
- ✅ Saves detailed schedules
- ✅ Logs stage transitions
