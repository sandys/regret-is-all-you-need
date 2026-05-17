# Regret Is All You Need

**WATCH FIRST** https://www.loom.com/share/8e6c4059a7004585b129a807ea49e2a7

> *A curriculum signal masquerading as a reward.*
> 
> Five-times-cheaper embodied LLM training via crowdsourced, regret-filtered curricula. Browser-based, fully containerized, byte-identical env path from authoring to rollout.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Status: Research Preview](https://img.shields.io/badge/Status-Research_Preview-orange.svg)]()

---

## What this is

Training embodied AI agents is expensive because the *environments* you train them in are expensive. Real teleoperation runs ~$20,000 an hour. Pure domain randomization in simulation wastes most of its compute on scenarios the agent already solves or never could. Learned adversary networks like PAIRED are slow to converge and produce uninterpretable garbage.

This project demonstrates a fourth path: **multiple cheap curriculum sources, regret-filtered**. We combine human-designed levels, OpenAI-generated adversarial levels, and procedurally-generated levels into a single training stream — scored by a browser-side oracle, sequenced by learnability — to fine-tune a small LLM agent on Tinker.

The headline result we're chasing: ~**5× fewer training steps** to reach the same agent performance as pure domain randomization, on an embodied 2D manipulation task.

The pitch is calibrated against modern Vision-Language-Action models (π0.5, GR00T N1.7, OpenVLA). We're not solving 3D robotics in 72 hours — we're demonstrating a cost-efficiency mechanism that ports directly to VLA fine-tuning.

---

## About the name

**Regret** comes from the PAIRED paper (Dennis et al., NeurIPS 2020) and the PLR lineage that followed (Jiang 2021, Robust-PLR, ACCEL, SFL/Rutherford 2024). It's the gap between what an optimal solver achieves on a level and what your current policy achieves — a measure of "how much room is there to learn on this level."

**The joke in the name** is that we actually proved, in the course of designing this system, that regret is *mathematically vacuous* as a gradient signal under GRPO — the group-relative baseline cancels out any per-level constant. So we use regret-derived **learnability** (`4·p·(1-p)`, where `p = policy_reward / oracle_reward`) to **sequence which levels enter training**, not as the reward the policy optimizes against. The reward stays oracle-normalized: `clip(policy_reward / oracle_reward, 0, 1)`.

So "regret is all you need" is technically true (it's the only thing we add to the standard RL recipe), and technically false (it's not in the gradient — it's in the dataloader). Both readings are correct.

---

## The B2DEMI benchmark

Internally, the environment is called **2D Embodied Manipulation With Inventory** — pasta cooking, dressed up like a real embodied-AI benchmark name. Agent navigates a 2D kitchen, picks up ingredients, brings them to a boiling pot in recipe order. Inventory matters. Wrong ingredient orders fail. Layout matters. It's a Griddly game, modified with per-step penalties, recipe randomization, and goal conditioning to give the LLM a real task.

The point isn't that this benchmark is hard. The point is that it's *cheap enough to actually run the experiment* in a hackathon timeframe, while preserving the structural properties (partial observability, goal-conditioning, sequential manipulation) that matter for the VLA bridge.

---

## How it works

### The three sources

```mermaid
flowchart TB
    subgraph Sources["1. Curriculum sources (cheap, diverse, interpretable)"]
        H[Humans design levels<br/>via browser editor]
        O[OpenAI generates levels<br/>adversarially conditioned<br/>on current agent stats]
        R[Procedural generation<br/>random kitchen layouts]
    end

    subgraph Scoring["2. Browser CDP scoring"]
        V[Validate level grid]
        S[Oracle solve via browser CDP]
        RP[Oracle replay → oracle_reward]
        PE[Gemini 2.5 Pro policy eval<br/>→ policy_reward]
    end

    subgraph Score["3. Derived signals"]
        REG[regret = oracle_reward − policy_reward]
        PR[policy_ratio = policy_reward / oracle_reward<br/>clipped to 0,1]
        L[learnability = 4 · p · 1−p]
    end

    subgraph Curriculum["4. Sorted curriculum"]
        RJ[regret_score/&lt;model&gt;/regret_scores.json<br/>highest learnability first]
    end

    subgraph Training["5. Tinker GRPO training"]
        T[Qwen3-4B + LoRA via Tinker<br/>--regret-task-set]
    end

    H --> V
    O --> V
    R --> V
    V --> S --> RP --> PE
    PE --> REG --> RJ
    PE --> PR --> L --> RJ
    RJ --> T

    style Sources fill:#fff4e1
    style Scoring fill:#e1f5ff
    style Score fill:#f0e8ff
    style Curriculum fill:#e8f5e8
    style Training fill:#ffe8e8
```

Three cheap sources feed one regret-filtered buffer. The buffer is sorted by learnability. Tinker trains Qwen3-4B with GRPO on that ordering.

### The browser is the env

The environment runs **inside WootzApp** (our Chromium fork) on an Android emulator. **ChromiumRL** is our CDP-level extension that exposes reward computation, oracle planning, and level validation as first-class browser APIs. Every reward in the system — for human authoring, oracle replay, policy rollout, and learnability metrics — comes from the same browser-side code path.

This matters: there is exactly **one implementation** of the environment's reward logic, running as compiled browser code. No Python ↔ JS drift. Humans designing levels see the same rewards that the LLM trains against.

```mermaid
flowchart LR
    subgraph Stack["The stack"]
        direction TB
        AE["Android emulator<br/>(Docker container)"]
        WA["WootzApp<br/>Chromium fork"]
        CR["ChromiumRL<br/>CDP extensions:<br/>validateGridLevel<br/>solveGridOracle<br/>computeGridReward<br/>computeLevelMetrics"]
        AE --> WA --> CR
    end

    subgraph Drivers["What talks to it"]
        direction TB
        EVAL["scripts/run_all_tasks.sh<br/>(eval orchestrator)"]
        TRAIN["scripts/train_griddly_tinker.py<br/>(GRPO trainer)"]
        SCORE["w8_rl.griddly.inventory_cli score<br/>(scoring pipeline)"]
    end

    EVAL -.->|CDP| CR
    TRAIN -.->|CDP| CR
    SCORE -.->|CDP| CR

    style Stack fill:#e1f5ff
    style Drivers fill:#fff4e1
```

### The three provider roles

The system uses three different LLM providers for three distinct roles, because each role has different cost/capability tradeoffs:

| Role | Provider | Why |
|---|---|---|
| **Level generation** (adversarial) | OpenAI `gpt-4.1-mini` | Cheap, strong structured output for level JSON, good at reasoning about agent failure modes |
| **Policy eval** (rollouts for scoring) | Gemini 2.5 Pro via Vertex AI | Cheap inference at scale, no fine-tuning needed, runs against frozen weights |
| **Policy training** (gradient updates) | Tinker on Qwen/Qwen3-4B-Instruct-2507 | Hosted LoRA training, GRPO supported, ~5× cheaper than self-hosted vLLM |

The training-time and eval-time models are different on purpose: Gemini is used while we *measure* a level's difficulty (which doesn't need a trainable model), and Tinker+Qwen is used when we actually *update weights*. This keeps eval costs low and training costs predictable.

---

## The actual loop, end to end

```
1. Generate levels (OpenAI or human via browser)
   ↓
2. Validate level grid via browser CDP
   ↓
3. Solve level optimally via browser CDP (oracle_reward)
   ↓
4. Run Gemini policy rollout via run_all_tasks.sh (policy_reward)
   ↓
5. Compute:
      regret_score   = oracle_reward − policy_reward
      policy_ratio   = clip(policy_reward / oracle_reward, 0, 1)
      learnability   = 4 · policy_ratio · (1 − policy_ratio)
   ↓
6. Persist to regret_score/<model>/regret_scores.json
   (highest learnability first, discarded levels last)
   ↓
7. Train Tinker with --regret-task-set pointing at that JSON
   GRPO with grouped rollouts + browser CDP rewards
```

Step 7's training reuses the same browser CDP rewards that step 4 used for measurement — same Wasm code, same reward semantics. The level scores in step 5 are computed against the policy that *exists at scoring time* (Gemini); when Tinker trains on those levels in step 7, learnability evolves as Qwen+LoRA improves. The persistent JSON file gets re-merged across scoring runs.

---

## Why this is novel

We didn't invent regret, or PLR, or GRPO. What we did:

1. **Replaced the learned adversary with three cheap sources.** PAIRED uses a CNN to generate levels and trains it via regret-maximization. We use humans (interpretable, free), OpenAI (interpretable, cheap, adversarially conditioned), and procedural generation (free, diverse). No second network to train. No bootstrap problem.

2. **Used regret only in the curriculum, not the gradient.** Discovered (and citable in the spec) that regret is mathematically vacuous as a gradient signal under GRPO's group-relative baseline. Routed regret through `WeightedRandomSampler`-equivalent curriculum ordering instead. The reward in the gradient is oracle-normalized return.

3. **Made the browser the single source of env semantics.** Every reward in the system — authoring, oracle replay, policy rollout, learnability — comes from the same compiled-browser-code path (ChromiumRL inside WootzApp). No Python re-implementation, no parity bugs, no drift over time.

4. **Three-provider stack for cost.** OpenAI for generation, Gemini for eval, Tinker for training. Each is the cheapest credible option for its role. Total LLM spend per full headline run is bounded and predictable.

The novelty is in the *composition*, not any single component. The lineage is honest: PAIRED 2020 → PLR 2021 → Robust-PLR 2021 → ACCEL 2023 → SFL/Rutherford 2024 → this. We cite the whole chain in the spec.

---

## Quick start

This README gives you the conceptual picture. **For the actual operator manual** — `.env` setup, Docker stack, WootzApp APK installation, Ray dashboard, Gemini credentials, snapshot management, and step-by-step commands — see the existing detailed docs in the repo:

- **Setup and quickstart**: scroll past this README's "About" section in the repo file tree to the existing operator manual (sections "Quickstart From A Clean Checkout", "Current Services", "Prerequisites")
- **The 10-OpenAI-levels + 5-human-levels learnability runbook**: [`EMBODIED_INVENTORY_LEARNABILITY_FLOW.md`](EMBODIED_INVENTORY_LEARNABILITY_FLOW.md)
- **Adding new games to the framework**: [`ADDING_NEW_GAMES.md`](ADDING_NEW_GAMES.md)
- **Tinker integration notes**: [`TINKER.md`](TINKER.md)
- **Curriculum command reference**: [`CURRICULUM_COMMANDS.md`](CURRICULUM_COMMANDS.md) and [`CURRICULUM_TRAINING.md`](CURRICULUM_TRAINING.md)
- **Deep-dive on the 2D Embodied Manipulation With Inventory pipeline**: [`skills/griddly-2d-embodied-inventory/`](skills/griddly-2d-embodied-inventory/)

The fastest path to a working demo from a clean checkout:

```bash
# 1. Place required files
cp .env.example .env  # fill in OPENAI_API_KEY, TINKER_API_KEY, GCP credentials
ls android_world/docker_setup/apks/WootzApp-x86_64.apk
ls secrets/gcp-service-account.json

# 2. Preflight
./scripts/griddly_doctor.sh --require-openai

# 3. Build the Docker stack
docker compose -f docker-compose.ray.yml --profile standalone build

# 4. Generate 10 OpenAI levels
python3 -m w8_rl.griddly.inventory_cli openai --count 10

# 5. Score them (browser CDP + Gemini)
# (see Section 8 of the operator manual for the full command)

# 6. Train Tinker on the regret-ordered task set
./scripts/run_all_tasks.sh \
  --tinker \
  --regret-task-set regret_score/gemini-2.5-pro/regret_scores.json \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --num-steps 50
```

If `--require-openai` fails preflight, fix every `[ERROR]` before continuing. Warnings are OK for features you aren't using.

---

## The headline experiment

Three training runs, identical except for curriculum source:

| Run | Source | Steps |
|---|---|---|
| **DR baseline** | 100% procedural generation | 1.5M |
| **Hybrid seed 1** | 80% regret-sorted PLR buffer (humans + OpenAI), 20% DR | 1.5M |
| **Hybrid seed 2** | Same hybrid, different RNG seed | 1.5M |

Identical hyperparameters. Evaluated on 30 hand-curated held-out test levels. The headline number is **at what training step does each run cross 0.6 mean test return**. Target: ~5× sample-efficiency advantage for hybrid.

Cost translation: Tinker pricing is per-token. ~5× fewer steps means ~5× fewer tokens means ~5× fewer dollars to reach the same agent quality.

---

## The pitch in one sentence

> A hybrid curriculum from three cheap sources (humans, OpenAI, procedural generation), filtered by learnability scoring with browser-side oracle rewards, produces a competent embodied LLM agent ~5× cheaper than pure domain randomization — demonstrated on a containerized 2D substrate where the env code path is byte-identical from human authoring to Qwen+Tinker training, with a methodology that ports directly to VLA fine-tuning.

---

## Research lineage

If you want to read the papers we're standing on:

- **PAIRED** (Dennis et al., NeurIPS 2020) — introduces regret in unsupervised environment design. We use the regret formulation; we don't use the learned-adversary mechanism. [arXiv:2012.02096](https://arxiv.org/abs/2012.02096)
- **PLR** (Jiang, Grefenstette, Rocktäschel, ICML 2021) — first uses regret as a *sampling-weight* signal rather than a reward. Foundational for what we do.
- **Robust-PLR / PLR⊥** (Jiang et al., NeurIPS 2021) — Nash-equilibrium properties of regret-weighted sampling. [arXiv:2110.02439](https://arxiv.org/abs/2110.02439)
- **ACCEL** (Parker-Holder et al., ICLR 2023) — evolutionary version of PLR.
- **SFL** (Rutherford et al., NeurIPS 2024) — shows classical regret approximations correlate with success rate, not regret; proposes `p(1-p)` learnability as the corrected signal. [arXiv:2408.15099](https://arxiv.org/abs/2408.15099). **This is the signal we actually use.**
- **When Greedy Wins** (Chen et al., Sept 2025) — empirical evidence that algorithmic-imitation rewards outperform regret-shaped rewards in LLM RL. [arXiv:2509.24923](https://arxiv.org/abs/2509.24923).
- **DeepSeekMath / GRPO** (Shao et al., 2024) — the training algorithm we use. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)

The TL;DR of that whole stack: **regret/learnability belongs in the curriculum (which levels to sample), not in the gradient (how to update on them).** That's what this project demonstrates.

---

## Stack

| Component | Role |
|---|---|
| **WootzApp** | Chromium fork hosting the env runtime; runs inside Android emulator |
| **ChromiumRL** | CDP extensions: `validateGridLevel`, `solveGridOracle`, `computeGridReward`, `computeLevelMetrics` |
| **Griddly** | The 2D grid-world game engine; provides Cook Me Pasta GDY |
| **Android emulator (Docker)** | Hosts WootzApp; orchestrated by `griddly-android-world` service |
| **Ray** | Worker pool and orchestration |
| **OpenAI gpt-4.1-mini** | Adversarial level generation |
| **Gemini 2.5 Pro (Vertex AI)** | Policy eval during scoring |
| **Tinker** (Thinking Machines) | LoRA fine-tuning of Qwen3-4B via GRPO |
| **Docker Compose** | Reproducible local deployment |

---

## Repository layout

```
.
├── android_world/              # Android emulator setup + WootzApp APK
├── baselines/                  # Comparison baselines
├── configs/                    # Run configs
├── docker/                     # Docker build assets
├── docusaurus/                 # Project documentation site
├── generated_tasks/            # OpenAI-generated and human-generated levels
│   └── 2D_Embodied_Manipulation_With_Inventory/
├── oracle_score/               # Persistent oracle scores per task_id
├── regret_score/               # Persistent regret/learnability per model
│   └── gemini-2.5-pro/
├── scripts/                    # Eval + training orchestrators
├── skills/                     # Operator runbooks
│   └── griddly-2d-embodied-inventory/
├── tasks/                      # Static task definitions
├── tests/                      # Unit and lint tests
├── w8_rl/                      # Core Python package (env, rewards, CLI)
└── w8_storage/                 # Persistent storage abstractions
```

The two directories you'll touch most as a new contributor: `w8_rl/griddly/` (env logic, CLI, scoring pipeline) and `scripts/` (the bash orchestrators).

---

## Status and limitations

- **Research preview.** This is hackathon-grade code with production aspirations. Expect rough edges.
- **The headline 5× number is a target**, not yet validated end-to-end with both seeds. The smoke run at hour 36 of the build determines whether it ships.
- **Not a robotics solution.** This trains embodied *LLM* agents on a 2D substrate. We claim the *methodology* (multi-source crowdsourced curriculum + regret-filtered sampling + oracle-normalized reward) ports to VLA fine-tuning. We don't claim to have demonstrated it on 3D physics.
- **Single env so far.** The framework supports adding new games (see `ADDING_NEW_GAMES.md`) but only B2DEMI (Cook Me Pasta) is wired end-to-end currently.

---

## Contributing

The fastest contributions to make:

1. **Design hard levels in the browser editor**, submit them, watch the agent fail at them. Each accepted human submission directly improves the training distribution. The whole project is a multiplayer experiment.
2. **Try a new env.** The `ADDING_NEW_GAMES.md` doc covers how to plug in another Griddly GDY. The same regret-filtered curriculum machinery should work on any env where you can run an oracle planner.
3. **Improve the OpenAI level prompts.** They're in `w8_rl/griddly/inventory_cli.py` under the `openai` subcommand. More adversarial conditioning → higher-learnability outputs → faster training.

---

## License

Apache 2.0. See [`LICENSE`](LICENSE).

---

## Citation

If this project helps your work, please cite the lineage papers above (especially PAIRED, PLR, and SFL) and link back to this repository.

---

*Built in 72 hours. Standing on the shoulders of every paper in `## Research lineage`.*
