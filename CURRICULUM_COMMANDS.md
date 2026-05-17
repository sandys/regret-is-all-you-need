# Griddly RL Curriculum Training - Command Reference

Complete guide to all training commands, parameters, and curriculum modes.

Current production entrypoint:

```bash
./scripts/run_all_tasks.sh --tinker --task 2D_Embodied_Manipulation_With_Inventory --policy stub
```

The current Docker services use `griddly-*` names. See `README.md` for build,
emulator, snapshot, eval, and training flow.

---

## 📋 Table of Contents
- [Quick Start](#quick-start)
- [Curriculum Modes](#curriculum-modes)
- [Command-Line Arguments](#command-line-arguments)
- [Training Examples](#training-examples)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Monitoring & Debugging](#monitoring--debugging)

---

## 🚀 Quick Start

### Basic Training (No Curriculum)
```bash
./scripts/run_all_tasks.sh --tinker --task griddly_labyrinth --policy stub
```
**What it does**: Trains on griddly_labyrinth with default settings (50 iterations, no curriculum)

### With Curriculum
```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --policy stub \
  --curriculum single_progressive \
  --iterations-per-stage 5
```
**What it does**: Trains on labyrinth with level-by-level progression (5 iterations per level)

---

## 🎯 Curriculum Modes

### Mode 1: `single_progressive` - Single Game, Level-by-Level

**Purpose**: Deep mastery of one game, progressive difficulty

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --policy stub \
  --curriculum single_progressive \
  --iterations-per-stage 5 \
  --max-levels 5
```

**Training Flow**:
```
Stage 0: griddly_labyrinth Level 0 → 5 iterations
  ↓ (tune hyperparameters: LR=4e-5, max_steps=20)
Stage 1: griddly_labyrinth Level 1 → 5 iterations
  ↓ (tune hyperparameters: LR=3.8e-5, max_steps=30)
Stage 2: griddly_labyrinth Level 2 → 5 iterations
  ↓ (tune hyperparameters: LR=3.6e-5, max_steps=40)
Stage 3: griddly_labyrinth Level 3 → 5 iterations
  ↓ (tune hyperparameters: LR=3.4e-5, max_steps=50)
Stage 4: griddly_labyrinth Level 4 → 5 iterations
  ↓ (tune hyperparameters: LR=3.2e-5, max_steps=60)
```

**Total**: 25 iterations, model learns each level progressively

---

### Mode 2: `multi_level_locked` - Multiple Games, Same Level

**Purpose**: Learn level 0 across many games, then advance to level 1 for all

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum multi_level_locked \
  --iterations-per-stage 10 \
  --max-levels 3
```

**Training Flow**:
```
Stage 0: [labyrinth, zelda, sokoban, bait, ...32 games] Level 0 → 10 iter
  ↓ (LR=4e-5, max_steps=20)
Stage 1: [labyrinth, zelda, sokoban, bait, ...32 games] Level 1 → 10 iter
  ↓ (LR=3.8e-5, max_steps=30)
Stage 2: [labyrinth, zelda, sokoban, bait, ...32 games] Level 2 → 10 iter
  ↓ (LR=3.6e-5, max_steps=40)
```

**Total**: 30 iterations across all tasks, focuses on same difficulty level

---

### Mode 3: `full` - Full Curriculum (All Games × All Levels)

**Purpose**: Comprehensive training for general game-playing agent

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum full \
  --iterations-per-stage 5 \
  --max-levels 5
```

**Training Flow**:
```
Stage 0: All 32 games, Level 0 → 5 iterations
  ↓ (LR=4e-5, max_steps=20)
Stage 1: All 32 games, Level 1 → 5 iterations
  ↓ (LR=3.8e-5, max_steps=30)
Stage 2: All 32 games, Level 2 → 5 iterations
  ↓ (LR=3.6e-5, max_steps=40)
Stage 3: All 32 games, Level 3 → 5 iterations
  ↓ (LR=3.4e-5, max_steps=50)
Stage 4: All 32 games, Level 4 → 5 iterations
  ↓ (LR=3.2e-5, max_steps=60)
Stage 5: All 32 games, ALL levels mixed → 10 iterations (final)
  ↓ (LR=3.0e-5, max_steps=70)
```

**Total**: 35 iterations, maximum generalization across all games and levels

---

### Mode 4: `random` - Random Baseline

**Purpose**: No curriculum structure, pure random sampling (baseline comparison)

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum random \
  --iterations-per-stage 25
```

**Training Flow**:
```
Stage 0: All games, all levels, random sampling → 25 iterations
```

**Total**: 25 iterations, no progressive structure

---

### Mode 5: `none` - Standard Training (Default)

**Purpose**: Original behavior, no curriculum

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --policy stub
  # --curriculum none is implicit
```

**Training Flow**:
```
All iterations on same task/level configuration
Uses --num-steps parameter (default: 50)
```

---

## ⚙️ Command-Line Arguments

### Required Arguments

#### `--tinker`
**Type**: Flag  
**Default**: None  
**Meaning**: Use Tinker RL training mode (vs. other modes like SkyRL)

**Example**:
```bash
--tinker
```

---

#### `--task <task_id>`
**Type**: String  
**Default**: None (trains on all tasks)  
**Meaning**: Specific Griddly task to train on

**Example**:
```bash
--task griddly_labyrinth
```

**Available tasks**:
- `griddly_labyrinth` - Maze navigation with traps
- `griddly_zelda` - Action-adventure with keys and doors
- `griddly_sokoban` - Box pushing puzzle
- `griddly_bait` - Resource collection
- `griddly_butterflies` - Catch butterflies, avoid spiders
- ... (32 total tasks in `tasks/` directory)

---

#### `--policy <policy_type>`
**Type**: String  
**Default**: None  
**Meaning**: Which policy to use for action generation

**Options**:
- `stub` - Qwen2.5-7B-Instruct via Tinker API (for training)
- `random` - Random action baseline
- `human` - Manual control (testing only)

**Example**:
```bash
--policy stub
```

---

### Curriculum Arguments

#### `--curriculum <mode>`
**Type**: String  
**Default**: `none`  
**Meaning**: Curriculum learning mode

**Options**:
- `single_progressive` - One game, level-by-level
- `multi_level_locked` - N games, same level per stage
- `full` - All games × all levels
- `random` - No structure, random sampling
- `none` - No curriculum (standard training)

**Example**:
```bash
--curriculum single_progressive
```

---

#### `--iterations-per-stage <n>`
**Type**: Integer  
**Default**: `5`  
**Meaning**: Number of training iterations per curriculum stage

**Example**:
```bash
--iterations-per-stage 10
```

**Effect**:
- Stage 0: 10 iterations
- Stage 1: 10 iterations
- ...
- Total = `10 × num_stages`

---

#### `--max-levels <n>`
**Type**: Integer  
**Default**: `5`  
**Meaning**: Maximum number of levels per game in curriculum

**Example**:
```bash
--max-levels 3
```

**Effect**: Curriculum only goes through levels 0, 1, 2

---

### Hyperparameter Arguments

#### `--learning-rate <lr>`
**Type**: Float  
**Default**: `4e-5`  
**Meaning**: Initial learning rate for Adam optimizer

**Example**:
```bash
--learning-rate 5e-5
```

**Recommended range**: `1e-6` to `1e-4`

---

#### `--lr-decay <factor>`
**Type**: Float  
**Default**: `0.95`  
**Meaning**: Learning rate decay factor applied each curriculum stage

**Example**:
```bash
--lr-decay 0.9
```

**Math**: `lr_stage_n = initial_lr × (lr_decay ^ n)`

**Example decay**:
```
Stage 0: 4e-5
Stage 1: 4e-5 × 0.95 = 3.8e-5
Stage 2: 4e-5 × 0.95² = 3.6e-5
Stage 3: 4e-5 × 0.95³ = 3.4e-5
```

---

#### `--group-size <n>`
**Type**: Integer  
**Default**: `2`  
**Meaning**: GRPO K parameter - number of parallel game rollouts per task for advantage computation

**Example**:
```bash
--group-size 4
```

**Effect**:
- More games → better advantage estimates
- Higher computational cost
- Recommended: 2-8

**What it does**:
```
For each task:
  Run K=4 games in parallel
  Compare their rewards to compute advantages
  Use advantages to update model weights
```

---

#### `--max-steps <n>`
**Type**: Integer  
**Default**: `20`  
**Meaning**: Initial maximum steps per game episode

**Example**:
```bash
--max-steps 30
```

**Effect**: Games end after 30 actions (or when done=True)

---

#### `--max-steps-increase <n>`
**Type**: Integer  
**Default**: `10`  
**Meaning**: Increase max_steps by this amount each curriculum stage

**Example**:
```bash
--max-steps-increase 15
```

**Stage progression**:
```
Stage 0: max_steps = 20
Stage 1: max_steps = 20 + 15 = 35
Stage 2: max_steps = 20 + 15×2 = 50
Stage 3: max_steps = 20 + 15×3 = 65
```

**Why increase**: As model improves, it can handle longer episodes

---

#### `--lora-rank <n>`
**Type**: Integer  
**Default**: `32`  
**Meaning**: LoRA rank for parameter-efficient fine-tuning

**Example**:
```bash
--lora-rank 64
```

**Effect**:
- Higher rank → more expressive but slower training
- Lower rank → faster but less capacity
- Recommended: 16-64

---

#### `--num-steps <n>`
**Type**: Integer  
**Default**: `50`  
**Meaning**: Total training iterations (only used when curriculum=none)

**Example**:
```bash
--num-steps 100
```

**Note**: Ignored when using curriculum modes (use `--iterations-per-stage` instead)

---

### Other Arguments

#### `--groups-per-batch <n>`
**Type**: Integer  
**Default**: `1`  
**Meaning**: Number of different tasks to train on per iteration

**Example**:
```bash
--groups-per-batch 2
```

**Effect**:
- `1` → Train on one task per iteration (recommended)
- `2` → Train on two tasks simultaneously
- Higher → mixes more tasks but confuses learning

---

#### `--max-tokens <n>`
**Type**: Integer  
**Default**: `2048`  
**Meaning**: Maximum tokens for LLM generation per action

**Example**:
```bash
--max-tokens 1024
```

**Effect**: Limits action generation length (Griddly actions are short, ~10 tokens)

---

#### `--output-dir <path>`
**Type**: String  
**Default**: `output/griddly_train`  
**Meaning**: Directory to save training metrics and checkpoints

**Example**:
```bash
--output-dir /path/to/output
```

**Saved files**:
- `metrics.jsonl` - Training metrics per iteration
- `curriculum_schedule.json` - Full curriculum plan (if using curriculum)

---

#### `--visible`
**Type**: Flag  
**Default**: Not visible  
**Meaning**: Show Android emulator GUI (for debugging)

**Example**:
```bash
--visible
```

**Use case**: Watch the agent play games in real-time

---

## 📊 Training Examples

### Example 1: Quick Test (Single Level, 3 Iterations)

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --policy stub \
  --curriculum single_progressive \
  --max-levels 1 \
  --iterations-per-stage 3
```

**Output**:
```
Stage 0: griddly_labyrinth Level 0 → 3 iterations
Total: 3 iterations
Time: ~5 minutes
```

---

### Example 2: Deep Single Game Training

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_zelda \
  --policy stub \
  --curriculum single_progressive \
  --iterations-per-stage 20 \
  --max-levels 5 \
  --learning-rate 5e-5 \
  --lr-decay 0.98
```

**Output**:
```
Stage 0: griddly_zelda Level 0 → 20 iterations (LR=5e-5)
Stage 1: griddly_zelda Level 1 → 20 iterations (LR=4.9e-5)
Stage 2: griddly_zelda Level 2 → 20 iterations (LR=4.8e-5)
Stage 3: griddly_zelda Level 3 → 20 iterations (LR=4.7e-5)
Stage 4: griddly_zelda Level 4 → 20 iterations (LR=4.6e-5)
Total: 100 iterations
Time: ~3-4 hours
```

---

### Example 3: Multi-Game Exploration

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum multi_level_locked \
  --iterations-per-stage 5 \
  --max-levels 2 \
  --group-size 4
```

**Output**:
```
Stage 0: All 32 games Level 0 → 5 iterations (4 games/task)
Stage 1: All 32 games Level 1 → 5 iterations (4 games/task)
Total: 10 iterations
Games played: 10 × 32 tasks × 4 rollouts = 1,280 games
Time: ~2 hours
```

---

### Example 4: Production Full Curriculum

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --policy stub \
  --curriculum full \
  --iterations-per-stage 15 \
  --max-levels 5 \
  --learning-rate 4e-5 \
  --lr-decay 0.95 \
  --max-steps 30 \
  --max-steps-increase 15 \
  --group-size 4
```

**Output**:
```
Stage 0: All games Level 0 → 15 iter (LR=4e-5, steps=30)
Stage 1: All games Level 1 → 15 iter (LR=3.8e-5, steps=45)
Stage 2: All games Level 2 → 15 iter (LR=3.6e-5, steps=60)
Stage 3: All games Level 3 → 15 iter (LR=3.4e-5, steps=75)
Stage 4: All games Level 4 → 15 iter (LR=3.2e-5, steps=90)
Stage 5: All games mixed → 30 iter (LR=3.0e-5, steps=105)
Total: 105 iterations
Games played: ~13,440 total games
Time: ~8-12 hours
```

---

### Example 5: Baseline Comparison (No Curriculum)

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --policy stub \
  --curriculum none \
  --num-steps 25
```

**Output**:
```
Standard training: 25 iterations on griddly_labyrinth
No curriculum, fixed hyperparameters
Time: ~30 minutes
```

---

## 🎛️ Hyperparameter Tuning Strategies

### Conservative (Stable Learning)
```bash
--learning-rate 2e-5 \
--lr-decay 0.98 \
--group-size 2 \
--max-steps 20 \
--max-steps-increase 5
```

**When to use**: First time training, unknown game difficulty

---

### Aggressive (Fast Learning)
```bash
--learning-rate 1e-4 \
--lr-decay 0.9 \
--group-size 4 \
--max-steps 50 \
--max-steps-increase 20
```

**When to use**: Simple games, need quick results

---

### Balanced (Recommended Default)
```bash
--learning-rate 4e-5 \
--lr-decay 0.95 \
--group-size 2 \
--max-steps 20 \
--max-steps-increase 10
```

**When to use**: General purpose, most games

---

## 📈 Monitoring & Debugging

### View Metrics During Training

```bash
# Watch metrics in real-time
tail -f output/griddly_train/metrics.jsonl
```

**Key metrics**:
- `reward/mean` - Average game score (should increase)
- `reward/max` - Best game score
- `loss` - Training loss (should decrease)
- `lr` - Current learning rate
- `stage_id` - Current curriculum stage
- `global_step` - Total iterations so far

---

### View Curriculum Schedule

```bash
# See full training plan
cat output/griddly_train/curriculum_schedule.json
```

**Example output**:
```json
{
  "mode": "single_progressive",
  "total_stages": 5,
  "total_iterations": 25,
  "stages": [
    {
      "stage_id": 0,
      "task_ids": ["griddly_labyrinth"],
      "level": 0,
      "iterations": 5,
      "learning_rate": 4e-05,
      "group_size": 2,
      "max_steps": 20
    },
    ...
  ]
}
```

---

### Debug with Visible Emulator

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_labyrinth \
  --policy stub \
  --visible \
  --curriculum single_progressive \
  --max-levels 1 \
  --iterations-per-stage 1
```

**Effect**: Opens emulator window, you can watch agent play

---

### Check Ray Cluster Status

```bash
cd /data/kritagya/SWE_rl/rollout-openenv
docker-compose -f docker-compose.ray.yml ps
```

**Expected output**:
```
NAME                STATUS
griddly-ray-head            running
griddly-ray-worker          running
griddly-android-world       running
```

---

## 🔧 Troubleshooting

### Issue: "No tasks found"

**Cause**: Invalid `--task` argument

**Fix**: Check available tasks:
```bash
ls tasks/
```

Use exact folder name:
```bash
--task griddly_labyrinth  # ✅ Correct
--task labyrinth          # ❌ Wrong
```

---

### Issue: Training too slow

**Cause**: Too many games per iteration

**Fix**: Reduce group_size:
```bash
--group-size 1  # Fastest (less accurate advantages)
--group-size 2  # Recommended balance
--group-size 4  # Slower but better training
```

---

### Issue: Model not learning

**Cause**: Learning rate too high/low, or mixing too many tasks

**Fix 1**: Adjust learning rate:
```bash
--learning-rate 2e-5  # Try lower
```

**Fix 2**: Use curriculum with single task:
```bash
--curriculum single_progressive --task griddly_labyrinth
```

---

### Issue: Games timing out

**Cause**: max_steps too high

**Fix**: Reduce max steps:
```bash
--max-steps 15 --max-steps-increase 5
```

---

## 📝 Summary of Key Commands

| Command | Quick Description |
|---------|-------------------|
| `--tinker` | Enable Tinker RL training mode |
| `--task <name>` | Train on specific game |
| `--policy stub` | Use Qwen2.5-7B policy |
| `--curriculum <mode>` | Set curriculum mode |
| `--iterations-per-stage <n>` | Iterations per curriculum stage |
| `--max-levels <n>` | Number of levels in curriculum |
| `--learning-rate <lr>` | Initial LR (default 4e-5) |
| `--lr-decay <f>` | LR decay factor (default 0.95) |
| `--group-size <n>` | GRPO K parameter (default 2) |
| `--max-steps <n>` | Initial max episode steps (default 20) |
| `--max-steps-increase <n>` | Increase steps per stage (default 10) |
| `--num-steps <n>` | Total iterations (no curriculum) |
| `--visible` | Show emulator GUI |

---

## 🎯 Recommended Workflows

### For Testing (5 minutes)
```bash
--curriculum single_progressive --max-levels 1 --iterations-per-stage 2
```

### For Research (1-2 hours)
```bash
--curriculum single_progressive --max-levels 3 --iterations-per-stage 10
```

### For Production (8+ hours)
```bash
--curriculum full --max-levels 5 --iterations-per-stage 20
```

---

**Need help?** Check the logs: `docker-compose -f docker-compose.ray.yml logs -f`
