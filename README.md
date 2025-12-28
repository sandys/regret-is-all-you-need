# SWE-RL: Visual Reinforcement Learning for Code Fixing

**Training AI agents to fix what they SEE, not just what tests say.**

A research infrastructure for training reinforcement learning agents on real-world frontend bugs using screenshot-based reward signals. SWE-RL enables AI systems to learn from visual feedback—fixing bugs that *look wrong*, not just bugs that fail tests.

---

## Table of Contents

- [Vision](#vision)
- [The Problem](#the-problem)
- [Our Solution](#our-solution)
- [Strategic Advantages](#strategic-advantages)
- [Technical Approach](#technical-approach)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Development Guide](#development-guide)
- [Research Context](#research-context)
- [Future Directions](#future-directions)
- [Custom ChromiumRL: Competitive Advantage](#custom-chromiumrl-competitive-advantage)

---

## Vision

The next generation of AI coding assistants must understand software the way humans do—not just through text and tests, but through **visual perception**. When a developer reports that "the chart is clipped" or "the button is invisible," they're describing something they *see*. Current AI systems cannot learn from this feedback because they have no visual grounding.

SWE-RL bridges this gap by introducing **visual reward signals** into the reinforcement learning loop for code-fixing agents. We capture what the code actually renders in a real browser and compare it to a known-good reference. This creates a training signal that reflects human perception of software correctness.

**Our thesis**: AI agents that can see their code running will fix bugs that text-only agents cannot detect, leading to more capable and aligned software engineering assistants.

---

## The Problem

Traditional software engineering benchmarks like SWE-bench evaluate code changes through test pass rates. But frontend bugs are fundamentally different: **they're visual**. A chart library can pass every unit test while still rendering clipped data points. A CSS change can break layouts without triggering any assertions. These bugs are invisible to traditional evaluation—you have to *see* them.

### Example: Chart.js Issue #8650

```
Bug:     The rightmost data point gets cut off in line charts
Cause:   Layout padding doesn't account for point radius
Result:  All tests pass, but the chart is visually broken
```

This class of bugs—rendering issues, layout problems, visual regressions—represents a **significant portion of real-world frontend issues** that current AI coding agents cannot properly evaluate or learn from.

### The Evaluation Gap

| Bug Type | Test-Based Evaluation | Visual Evaluation |
|----------|----------------------|-------------------|
| Logic errors | Detectable | Detectable |
| Type errors | Detectable | Detectable |
| **Rendering bugs** | Often missed | **Detectable** |
| **Layout issues** | Often missed | **Detectable** |
| **Visual regressions** | Often missed | **Detectable** |

Without visual signals, agents trained purely on test outcomes will never learn to fix—or even recognize—an entire category of real-world bugs.

---

## Our Solution

SWE-RL introduces **visual reward signals** for training AI agents on frontend bug fixing. Instead of only checking if tests pass, we capture screenshots and compute perceptual similarity between the agent's output and a known-good reference.

### The Visual Reward Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│                          TRAINING LOOP                               │
│                                                                      │
│    Agent                    Environment                 Reward       │
│    ┌────┐                   ┌─────────┐               ┌──────────┐  │
│    │Edit│ ──action──────────▶│ Apply   │               │          │  │
│    │Code│                   │ Patch   │               │ SSIM     │  │
│    └────┘                   └────┬────┘               │ Compare  │  │
│       ▲                          │                    │          │  │
│       │                          ▼                    └────┬─────┘  │
│       │                    ┌─────────┐                     │        │
│       │                    │ Render  │ ──screenshot────────▶        │
│       │                    │ in      │                     │        │
│       │                    │ Browser │                     │        │
│       │                    └─────────┘                     │        │
│       │                                                    │        │
│       └────────────────────reward──────────────────────────┘        │
│                                                                      │
│    reward = 0.5 × test_pass_rate + 0.5 × SSIM(current, gold)        │
└──────────────────────────────────────────────────────────────────────┘
```

### Reward Signal Composition

```python
# Traditional Reward (binary)
test_reward = 1.0 if all_tests_pass else 0.0

# Visual Reward (continuous)
visual_reward = SSIM(current_screenshot, gold_screenshot)  # 0.0 to 1.0

# Composite Reward (configurable)
composite_reward = 0.5 * test_reward + 0.5 * visual_reward
```

This composite signal enables agents to:
- Receive **partial credit** for visual improvements even before tests pass
- Learn to recognize **visual correctness** as a first-class objective
- Fix bugs that have no test coverage but are visually obvious

---

## Strategic Advantages

### 1. First Visual RL Framework for SWE-bench

SWE-RL is the first system to bring visual perception to the SWE-bench ecosystem. While prior work focuses on test-based evaluation, we extend the paradigm to multimodal, perceptual assessment.

### 2. Real Browser Rendering

We use a **real Android Chrome browser** via Chrome DevTools Protocol (CDP), not synthetic or headless rendering. This ensures:
- Production-accurate rendering behavior
- Real-world font rendering, anti-aliasing, and layout
- Mobile and desktop viewport testing
- Ground truth that matches what users actually see

### 3. Grounded in Real GitHub Issues

Tasks come from **SWE-bench Multimodal**, a curated dataset of 617 real GitHub issues from 17 popular JavaScript repositories. These aren't synthetic benchmarks—they're actual bugs reported by real developers with visual artifacts showing before/after states.

### 4. Reproducible Infrastructure

The entire system runs in Docker containers:
- **No host dependencies** beyond Docker and KVM
- **Consistent environments** across development and CI/CD
- **Isolated execution** prevents interference between tasks
- **Portable** to any cloud or local environment

### 5. Extensible Framework

Built on Prime Environments, supporting **90+ RL benchmarks** across domains. The modular architecture makes it straightforward to:
- Add new task types and repositories
- Implement alternative reward functions
- Integrate with different agent frameworks
- Scale to distributed training

### 6. Trajectory Collection for SFT

Every agent interaction is logged as a **trajectory** with full state, action, thought, and reward history. These trajectories can be used directly for supervised fine-tuning, creating a flywheel for continuous improvement.

---

## Technical Approach

### Why SWE-bench Multimodal?

We chose [SWE-bench Multimodal](https://www.swebench.com/multimodal) as our foundation because:

1. **Real bugs from real projects**: 617 issues from Chart.js, D3, Plotly, React, Vue, and 12 other major JavaScript libraries
2. **Visual ground truth**: Each issue includes before/after screenshots showing what "fixed" looks like
3. **Patch availability**: Known-good patches enable gold screenshot capture
4. **Community validation**: Built on the SWE-bench methodology, widely adopted in AI coding research

**Supported Repositories:**
- **Visualization**: Chart.js, D3, Plotly, OpenLayers
- **UI Frameworks**: React, Vue, Angular
- **Design Systems**: Carbon, Grommet, Alibaba Fusion
- **CSS Frameworks**: Tailwind, Bootstrap
- **Code Tools**: Prettier, ESLint, Highlight.js, Prism

### Why Android Emulator?

We use a real Android emulator running Chrome because:

| Alternative | Why Not |
|-------------|---------|
| Headless Chrome | Rendering differs from real browsers; no GPU acceleration |
| Puppeteer screenshots | Limited to single process; no mobile viewport testing |
| Selenium | Slow, flaky, requires complex setup |
| **Android Chrome** | **Real rendering, CDP access, mobile + desktop viewports** |

The Android emulator provides:
- **Real Chrome rendering engine** with full GPU acceleration
- **Viewport control**: Test both mobile (default) and desktop (1280x720) layouts
- **Chrome DevTools Protocol**: Programmatic control via WebSocket
- **Production parity**: Same browser millions of users run

### Why SSIM?

[Structural Similarity Index (SSIM)](https://en.wikipedia.org/wiki/Structural_similarity) is a perceptual metric that compares images the way humans do—considering luminance, contrast, and structure rather than pixel-by-pixel differences.

```python
from skimage.metrics import structural_similarity as ssim

score = ssim(gold_screenshot, agent_screenshot, channel_axis=2)
# Returns 0.0 (completely different) to 1.0 (identical)
```

**Why SSIM over alternatives:**

| Metric | Pros | Cons |
|--------|------|------|
| Pixel diff | Fast | Sensitive to anti-aliasing, minor shifts |
| MSE | Simple | Not perceptually meaningful |
| **SSIM** | **Perceptually aligned, robust** | Slightly slower |
| LPIPS | Learned, very accurate | Requires neural network |

SSIM strikes the right balance: fast enough for training loops, perceptually meaningful enough to guide learning.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Docker Network: swe-rl-net                     │
│                                                                          │
│  ┌────────────────┐       ┌────────────────┐       ┌────────────────┐   │
│  │     Agent      │  CDP  │    Android     │  HTTP │     Task       │   │
│  │   Container    │──────▶│   Container    │◀──────│   Container    │   │
│  │                │       │                │       │                │   │
│  │  • swe_rl/     │       │  • Emulator    │       │  • Buggy repo  │   │
│  │  • Claude API  │       │  • Chrome      │       │  • npm serve   │   │
│  │  • Orchestrate │◀──────│  • Screenshot  │       │  • Port 3000   │   │
│  │  • Compute     │  PNG  │  • Navigate    │       │                │   │
│  │    Reward      │       └────────────────┘       └────────────────┘   │
│  └────────────────┘                                                      │
│          │                                                               │
│          │         ┌────────────────┐                                    │
│          └────────▶│    Gold        │ (temporary, for gold screenshot)   │
│                    │   Container    │                                    │
│                    └────────────────┘                                    │
│                                                                          │
│          reward = SSIM(current_screenshot, gold_screenshot)              │
└─────────────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Reset**: Agent spawns a Task container with buggy code at the issue's base commit
2. **Gold Capture**: System spawns a temporary Gold container with the fix applied, captures reference screenshot
3. **Agent Loop**: Agent reads code, makes edits, executes commands in the Task container
4. **Visual Feedback**: After each action, Chrome navigates to the dev server and captures a screenshot
5. **Reward Computation**: SSIM compares current screenshot to gold; combined with test results
6. **Trajectory Logging**: Full state, action, thought, and reward saved for SFT

### Key Technologies

| Component | Technology | Purpose |
|-----------|------------|---------|
| Browser Automation | Chrome DevTools Protocol (CDP) | WebSocket-based screenshot and navigation |
| Visual Similarity | SSIM (scikit-image) | Perceptual image comparison |
| Container Orchestration | Docker + Docker Compose | Isolated, reproducible execution |
| Process Supervision | s6-overlay | Reliable service management |
| LLM Agent | Claude API (Anthropic) | Reasoning and code editing |
| Dataset | HuggingFace Datasets | SWE-bench Multimodal loading |

---

## Quickstart

### Prerequisites

- **Docker** and **Docker Compose** (v2.0+)
- **Linux with KVM support** (`/dev/kvm` for Android emulator acceleration)
- **8GB+ RAM** recommended (Android emulator requires ~4GB)
- **Anthropic API key** (for Claude-powered agent)

### 1. Clone and Setup

```bash
# Clone the repository
git clone https://github.com/your-org/swe-rl.git
cd swe-rl

# Create environment file
echo "ANTHROPIC_API_KEY=your-api-key-here" > .env
```

### 2. Build Containers

```bash
# Build all containers (first run takes ~10-15 minutes)
docker compose build

# The build includes:
# - Android emulator with Chrome
# - Agent controller with swe_rl package
# - Example task containers
```

### 3. Start the Environment

```bash
# Start the Android emulator (wait for healthy status)
docker compose up -d android

# Check status (wait for "healthy")
docker compose ps

# Expected output:
# NAME            STATUS                   PORTS
# android-world   Up 2 minutes (healthy)   5555->5555, 9224->9224
```

### 4. Run the Demo

```bash
# Install dependencies on host (for running test scripts)
pip install -e .

# Run the visual reward demo (from host, connects to localhost:9224)
python scripts/test_real_tasks.py

# Or run the agent container interactively
docker compose run agent bash
```

### 5. Verify Visual Rewards

```bash
# Check output screenshots
ls -la output/real_task_tests/

# View the screenshots to confirm visual differences
# - *_buggy.png: Screenshot of buggy code
# - *_gold.png: Screenshot of fixed code
# - *_fixed.png: Screenshot after simulated fix
```

**Expected Output:**
```
============================================================
Testing task: real_task3
============================================================
Starting GOLD container...
Gold screenshot captured
Starting BUGGY container...
Buggy screenshot captured
Simulating fix application...
Fixed screenshot captured

VISUAL REWARD RESULTS for real_task3:
  Gold vs Buggy: 0.9858
  Gold vs Fixed: 1.0000
  Improvement:   0.0142

SUCCESS: Task real_task3 passed!

SUMMARY - REAL TASK CONTAINERS WITH NATIVE DEV SERVERS
============================================================
  real_task1: PASS (CSS color bug)
  real_task2: PASS (Button visibility bug)
  real_task3: PASS (JavaScript sorting bug)

Total: 3/3 tasks passed
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | Required | Claude API key for agent reasoning |
| `CDP_URL` | `http://android:9224` | Chrome DevTools Protocol endpoint |
| `CHROME_DESKTOP_MODE` | `1` | Set to `1` for desktop viewport (1280x720) |
| `DOCKER_NETWORK` | `swe-rl_swe-rl-net` | Docker network for container communication |
| `LOG_LEVEL` | `INFO` | Logging verbosity (DEBUG, INFO, WARNING, ERROR) |

### Configuration File

Create `configs/custom.yaml` to override defaults:

```yaml
llm:
  model: claude-sonnet-4-20250514
  max_tokens: 4096
  temperature: 0.0

cdp:
  url: http://localhost:9224
  desktop_mode: true
  viewport_width: 1280
  viewport_height: 720

environment:
  max_steps: 30
  timeout_seconds: 600
  wait_after_action: 2.0

reward:
  test_weight: 0.5
  visual_weight: 0.5
  mode: weighted  # weighted, multiplicative, hierarchical
  success_threshold: 0.9

collection:
  output_dir: trajectories
  save_screenshots: true
```

### Reward Modes

| Mode | Formula | Use Case |
|------|---------|----------|
| `weighted` | `0.5 * test + 0.5 * visual` | Balanced learning (default) |
| `multiplicative` | `test * visual` | Both signals must be high |
| `hierarchical` | `visual if test > 0.9 else 0` | Tests gate visual reward |

---

## Development Guide

### Project Structure

```
SWE-RL/
├── docker-compose.yml              # Container orchestration
├── Dockerfile.agent                # Agent container image
├── pyproject.toml                  # Python package configuration
├── README.md                       # This file
│
├── swe_rl/                         # Main Python package
│   ├── agent/
│   │   └── codeact_agent.py        # Claude-powered ReAct agent
│   ├── browser/
│   │   └── cdp_client.py           # Chrome DevTools Protocol client
│   ├── env/
│   │   └── swe_bench_visual.py     # RL environment (Gym-style)
│   ├── rewards/
│   │   ├── visual.py               # SSIM computation
│   │   └── composite.py            # Reward combination
│   ├── tasks/
│   │   ├── task.py                 # Task dataclass
│   │   ├── swebench_loader.py      # HuggingFace dataset loader
│   │   └── docker_builder.py       # Dynamic image generation
│   ├── runtime/
│   │   └── sandbox.py              # Docker container management
│   ├── collection/
│   │   └── trajectory.py           # Trajectory data structures
│   ├── config.py                   # Configuration management
│   └── cli.py                      # Command-line interface
│
├── scripts/                        # Development and testing scripts
│   ├── test_real_tasks.py          # Full pipeline test
│   ├── test_visual_reward.py       # SSIM validation
│   ├── test_cdp_screenshot.py      # CDP connection test
│   └── test_tasks/                 # Example task containers
│       ├── real_task1/             # CSS color bug
│       ├── real_task2/             # Button visibility bug
│       └── real_task3/             # JavaScript sorting bug
│
├── android_world/                  # Android emulator infrastructure
│   ├── Dockerfile                  # Emulator image
│   └── docker_setup/
│       └── s6/                     # Service supervision scripts
│
├── configs/                        # Configuration files
│   └── default.yaml
│
└── prime_environments/             # Extended benchmark suite (90+)
```

### Running Tests

```bash
# Test CDP connection
docker compose run agent python -m scripts.test_cdp_screenshot

# Test visual reward computation
docker compose run agent python -m scripts.test_visual_reward

# Test full pipeline with real tasks
docker compose run agent python -m scripts.test_real_tasks

# Run unit tests
docker compose run agent pytest tests/
```

### Debugging

```bash
# Check container status
docker compose ps

# View Android emulator logs
docker logs android-world 2>&1 | tail -100

# Test CDP endpoint directly
curl -s -H "Host: localhost" http://localhost:9224/json/version

# Interactive shell in agent container
docker compose run agent bash

# Restart Chrome in emulator
docker exec android-world adb shell am force-stop com.android.chrome
docker exec android-world adb shell am start -n com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity

# Re-establish CDP bridge
docker exec android-world adb forward tcp:9222 localabstract:chrome_devtools_remote
```

### Adding New Tasks

1. **Create task directory:**
```bash
mkdir -p scripts/test_tasks/my_task
cd scripts/test_tasks/my_task
```

2. **Create Dockerfile (buggy version):**
```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package.json .
RUN npm install
COPY index.html .
COPY src/buggy/app.js .
EXPOSE 3000
CMD ["npm", "run", "dev"]
```

3. **Create Dockerfile.gold (fixed version):**
```dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package.json .
RUN npm install
COPY index.html .
COPY src/gold/app.js .
EXPOSE 3000
CMD ["npm", "run", "dev"]
```

4. **Create source files with bug and fix**

5. **Add to test harness in `scripts/test_real_tasks.py`**

### Key APIs

**SWEBenchVisualEnv (Gym-style interface):**
```python
from swe_rl.env.swe_bench_visual import SWEBenchVisualEnv
from swe_rl.tasks.swebench_loader import SWEBenchMultimodalLoader

# Load a task
loader = SWEBenchMultimodalLoader()
task = loader.get_task("chartjs__Chart.js-8650")

# Create environment
async with SWEBenchVisualEnv() as env:
    # Reset with task
    obs = await env.reset(task)

    # Agent loop
    while not done:
        action = agent.act(obs)
        obs, reward, done, info = await env.step(action)

        # reward includes visual_reward in info
        print(f"Visual reward: {info['visual_reward']:.4f}")
```

**CDPClient (browser automation):**
```python
from swe_rl.browser.cdp_client import CDPClient

async with CDPClient("http://localhost:9224") as cdp:
    await cdp.set_desktop_mode(width=1280, height=720)
    await cdp.navigate("http://task-container:3000/")
    screenshot_b64 = await cdp.capture_screenshot()
```

**Visual Reward (SSIM):**
```python
from swe_rl.rewards.visual import compute_screenshot_similarity

similarity = compute_screenshot_similarity(gold_b64, current_b64)
# Returns 0.0 (completely different) to 1.0 (identical)
```

---

## Research Context

### Integration with Prime Environments

SWE-RL is built on [Prime Environments](https://github.com/PrimeIntellect-ai/prime-environments), a unified framework for RL environment design. This provides:

- **Standardized interfaces** across 90+ benchmarks
- **Automated evaluation** infrastructure
- **Multi-turn, tool-based** agent support
- **Distributed training** compatibility

### AndroidWorld Benchmark

The Android emulator infrastructure leverages Google Research's [AndroidWorld](https://github.com/google-research/android_world):

- 116 hand-crafted tasks across 20 real Android apps
- Dynamic task instantiation with millions of variations
- Durable reward signals for reliable evaluation

### SWE-bench Multimodal Dataset

Tasks are sourced from [SWE-bench Multimodal](https://www.swebench.com/multimodal):

- **617 real GitHub issues** from 17 JavaScript repositories
- **Visual artifacts** (screenshots) for before/after comparison
- **Ground-truth patches** from actual bug fixes
- **HuggingFace integration** for easy loading

---

## Future Directions

### Near-Term

- **Full SWE-bench Multimodal integration**: Process all 617 tasks with visual rewards
- **Multi-agent evaluation**: Compare Claude, GPT-4, and open-source agents
- **Curriculum learning**: Progress from simple CSS fixes to complex rendering bugs

### Medium-Term

- **Component-level rewards**: Identify which specific UI elements are broken
- **Cross-browser testing**: Extend to Firefox, Safari viewport emulation
- **Diff-based rewards**: Reward incremental visual improvements

### Long-Term

- **End-to-end training**: Use visual rewards for RL fine-tuning
- **Natural language feedback**: Combine visual rewards with LLM-based code review
- **Human-in-the-loop**: Allow human feedback on visual correctness

---

## Custom ChromiumRL: Competitive Advantage

> **"Your Competitive Advantage: Custom ChromiumRL CDP domain provides signals competitors cannot access."**

### The Limitation of Standard Tools

Current browser automation tools (Puppeteer, Playwright, Selenium) use Chrome DevTools Protocol (CDP), but only access **~5% of the browser's rendering state**. They can capture screenshots and query the DOM, but cannot access:

- **Layout tree**: Full bounding boxes, overflow state, clipping regions
- **Paint operations**: Display lists, paint chunks, invalidation data
- **Compositing decisions**: GPU layer structure, compositing reasons
- **Structural diffs**: Element-level change detection between states

This means competitors are limited to **pixel-based comparison** (SSIM), which is:
- Noisy (sensitive to anti-aliasing, fonts, timing)
- Opaque (can't explain *why* something is wrong)
- Coarse (similar vs different, no granularity)

### ChromiumRL: Exposing the Other 95%

ChromiumRL is a custom Chromium fork that adds **5 new CDP domains** exposing internal Blink rendering state:

| Domain | What It Exposes |
|--------|-----------------|
| `LayoutState` | Full layout tree with bounding boxes, overflow, visibility, scroll state |
| `PaintState` | Display list operations, paint chunks, invalidation regions |
| `CompositeState` | GPU layer tree, compositing reasons, texture allocations |
| `RenderDiff` | Structural diff between snapshots (elements added/removed/moved) |
| `SemanticValidation` | Layout correctness issues (clipping, truncation, overlap) |

### Why This Matters for RL

**Current reward (SSIM-only):**
```python
reward = ssim(gold_screenshot, current_screenshot)  # Single noisy float
```

**ChromiumRL reward (multi-signal):**
```python
reward = ChromiumRLReward(
    layout=0.95,      # Layout tree similarity
    elements=0.88,    # Per-element correctness
    semantic=1.0,     # No validation issues
    visual=0.97,      # SSIM as verification

    # INTERPRETABLE FEEDBACK
    issues=[
        "Element #chart-container clipped by 15px on right",
        "Text in #tooltip truncated (expected 'Value: 100' got 'Value: 1...')",
    ]
)
```

### Competitive Moat

| Capability | Standard CDP | Puppeteer/Playwright | **ChromiumRL** |
|------------|--------------|---------------------|----------------|
| Screenshot | Yes | Yes | Yes |
| DOM tree | Yes | Yes | Yes |
| **Layout tree** | No | No | **Yes** |
| **Overflow detection** | No | No | **Yes** |
| **Clipping detection** | No | No | **Yes** |
| **Paint operations** | No | No | **Yes** |
| **Structural diff** | No | No | **Yes** |
| **Semantic validation** | No | No | **Yes** |
| **Interpretable feedback** | No | No | **Yes** |

**Key insight**: These signals are **impossible to access without a Chromium fork**. Competitors using standard CDP will never have access to layout tree internals, paint operations, or compositing decisions.

### Implementation Roadmap

**Phase 1: Enhanced Standard CDP** (Now)
- Maximize existing CDP: `DOM.getBoxModel()`, `CSS.getComputedStyleForNode()`
- JavaScript instrumentation: ResizeObserver, IntersectionObserver
- DOM-based structural comparison

**Phase 2: ChromiumRL Fork** (Next)
- Fork chromium/chromium
- Implement custom CDP domains in Blink inspector
- Hook into LayoutNG, PaintController, PaintArtifactCompositor
- Build ChromiumRL Docker image

**Phase 3: Advanced Rewards** (Future)
- Train reward models on ChromiumRL signals
- Semantic validation rule engine
- Curriculum learning based on issue complexity

### Technical Architecture

ChromiumRL hooks into Blink's rendering pipeline:

```
DOM Tree --> Style --> Layout (LayoutNG) --> Pre-Paint --> Paint --> Composite
                             |                   |           |
                        LayoutState          PaintState  CompositeState
                             |                   |           |
                       +------------------------------------------+
                       |            RenderDiff Domain             |
                       |    (Structural comparison to gold)       |
                       +------------------------------------------+
                                          |
                       +------------------------------------------+
                       |       SemanticValidation Domain          |
                       |    (Clipping, truncation, overlap)       |
                       +------------------------------------------+
```

**Key C++ Classes to Hook Into:**

```cpp
// LAYOUT - third_party/blink/renderer/core/layout/
class LayoutBox : public LayoutObject {
  LayoutRect ContentBoxRect();      // Content area
  LayoutRect PaddingBoxRect();      // Content + padding
  LayoutRect BorderBoxRect();       // Content + padding + border
  LayoutRect OverflowClipRect();    // Clipping region
  bool HasOverflowClip() const;     // Is content clipped?
};

// PAINT - third_party/blink/renderer/core/paint/
class PaintController {
  DisplayItemList& GetDisplayItemList();  // All paint operations
  Vector<PaintChunk>& GetPaintChunks();   // Grouped by properties
};

// COMPOSITING - cc/layers/
class Layer {
  CompositingReasons GetCompositingReasons();  // Why GPU-layered
  gfx::Transform GetTargetTransform();
  float Opacity();
};
```

**CDP Protocol Definition (PDL):**

```
domain LayoutState
  command getLayoutTree
    returns
      array of LayoutNode nodes
      integer rootNodeId

  command detectOverflow
    returns
      array of OverflowInfo overflows

  type LayoutNode
    integer nodeId
    Rectangle contentBox
    Rectangle borderBox
    boolean isOverflowing
    boolean isClipped
    Rectangle clipRect optional
```

The custom domains are implemented as CDP agents in `third_party/blink/renderer/core/inspector/`, exposing internal data structures via JSON over WebSocket.

---

## Citation

If you use SWE-RL in your research, please cite:

```bibtex
@software{swe-rl,
  title = {SWE-RL: Visual Reinforcement Learning for Code Fixing},
  author = {SWE-RL Team},
  year = {2025},
  url = {https://github.com/your-org/swe-rl}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- [SWE-bench](https://www.swebench.com/) team for the benchmark infrastructure
- [Google Research](https://github.com/google-research/android_world) for AndroidWorld
- [Prime Intellect](https://github.com/PrimeIntellect-ai/prime-environments) for the environments framework
- [Anthropic](https://www.anthropic.com/) for Claude API
- The open-source maintainers of Chart.js, D3, React, and other frontend libraries
