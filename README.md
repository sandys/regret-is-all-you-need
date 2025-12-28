# SWE-RL: Visual Reinforcement Learning for Frontend Bug Fixing

**Training AI agents to fix what they SEE, not just what tests say.**

A research infrastructure for training reinforcement learning agents on real-world frontend visual bugs using screenshot-based reward signals.

---

## The Problem

Traditional software engineering benchmarks like SWE-bench evaluate code changes through test pass rates. But frontend bugs are fundamentally different: **they're visual**. A chart library can pass every unit test while still rendering clipped data points. A CSS change can break layouts without triggering any assertions. These bugs are invisible to traditional evaluation—you have to *see* them.

**Example: Chart.js Issue #8650**
```
Bug: The rightmost data point gets cut off in line charts
Cause: Layout padding doesn't account for point radius
Result: All tests pass, but the chart is visually broken
```

This class of bugs—rendering issues, layout problems, visual regressions—represents a significant portion of real-world frontend issues that current AI coding agents cannot properly evaluate or learn from.

---

## Our Solution

SWE-RL introduces **visual reward signals** for training AI agents on frontend bug fixing. Instead of only checking if tests pass, we capture screenshots and compute perceptual similarity between the agent's output and a known-good reference.

```
Traditional Reward:  test_pass_rate → 0 or 1
Visual Reward:       SSIM(screenshot, gold_reference) → 0.0 to 1.0
Composite Reward:    0.5 × test_pass_rate + 0.5 × visual_similarity
```

This enables agents to learn from visual feedback—fixing bugs that look wrong, not just bugs that fail tests.

---

## Strategic Advantages

| Advantage | Description |
|-----------|-------------|
| **First Visual RL for SWE-bench** | Extends the SWE-bench paradigm to multimodal, visual evaluation |
| **Real Browser Rendering** | Uses Android Chrome as ground truth—not synthetic or headless rendering |
| **Composite Reward Function** | Combines test-based (correctness) and visual (perception) signals |
| **Reproducible Infrastructure** | Fully containerized—no dependency issues, works anywhere Docker runs |
| **Extensible Framework** | Built on Prime Environments, supporting 90+ RL benchmarks |
| **Real-World Grounding** | Uses actual GitHub issues from popular open-source projects |

---

## Technical Approach

### Why SWE-bench Multimodal?

We build on [SWE-bench Multimodal](https://www.swebench.com/multimodal), a dataset of **617 real GitHub issues** from 17 JavaScript repositories that include visual artifacts. These are actual bugs reported by developers, with before/after screenshots showing what "fixed" looks like.

**Supported Repositories:**
- Chart.js, D3, Plotly (visualization)
- React, Vue, Angular (frameworks)
- Tailwind, Bootstrap (CSS)
- And 10+ more frontend libraries

### Why Android Emulator?

We use a real Android emulator running Chrome because:
- **Real rendering**: Browser engines have complex, stateful rendering pipelines
- **Viewport control**: Test both mobile (default) and desktop (1280x720) layouts
- **Production parity**: Same browser users actually run
- **CDP access**: Chrome DevTools Protocol enables programmatic control

### Why SSIM?

[Structural Similarity Index (SSIM)](https://en.wikipedia.org/wiki/Structural_similarity) is a perceptual metric that compares images the way humans do—considering luminance, contrast, and structure rather than pixel-by-pixel differences.

```python
from skimage.metrics import structural_similarity as ssim

score = ssim(gold_screenshot, agent_screenshot, channel_axis=2)
# Returns 0.0 (completely different) to 1.0 (identical)
```

SSIM is robust to minor rendering variations while sensitive to actual visual differences.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Docker Network                                 │
│                                                                          │
│  ┌────────────────┐       ┌────────────────┐       ┌────────────────┐   │
│  │    Runner      │  CDP  │    Android     │  HTTP │     Task       │   │
│  │   Container    │──────▶│   Container    │──────▶│   Container    │   │
│  │                │       │                │       │                │   │
│  │  • RL Agent    │       │  • Emulator    │       │  • Bug repro   │   │
│  │  • Orchestrate │       │  • Chrome      │       │  • npm serve   │   │
│  │  • Compute     │◀──────│  • Screenshot  │       │  • Chart.js    │   │
│  │    Reward      │  PNG  │  • Navigate    │       │                │   │
│  └────────────────┘       └────────────────┘       └────────────────┘   │
│                                                                          │
│          reward = SSIM(current_screenshot, gold_screenshot)              │
└─────────────────────────────────────────────────────────────────────────┘
```

**Data Flow:**
1. Runner spawns an ephemeral Task container with the buggy code
2. Runner instructs Android Chrome to navigate to the task URL via CDP
3. Android renders the page and returns a screenshot
4. Runner computes SSIM between screenshot and gold reference
5. Reward signal guides agent learning

**Key Technologies:**
- **Chrome DevTools Protocol (CDP)**: WebSocket-based browser automation
- **socat**: TCP bridge exposing Chrome's debugging port to Docker network
- **s6-overlay**: Process supervision for reliable container services
- **SSIM**: Perceptual image similarity metric

---

## Quickstart

### Prerequisites

- Docker and Docker Compose
- Linux with KVM support (`/dev/kvm` for Android emulator acceleration)
- 8GB+ RAM recommended

### Build

```bash
# Clone the repository
git clone https://github.com/anthropics/swe-rl.git
cd swe-rl

# Build all containers (first run takes ~10 minutes)
docker compose build
```

### Run Demo

```bash
# Start Android emulator and run the Chart.js demo
docker compose run runner python run_demo.py
```

**Expected Output:**
```
============================================================
Frontend RL Environment Demo
Task: chartjs__Chart.js-8650
Bug: Rightmost data point gets cut off in line chart
============================================================
PHASE 1: Capturing GOLD state (fixed chart)
Captured GOLD screenshot (7076 bytes)

PHASE 2: Showing BUGGY state (chart with clipped point)
Captured BUGGY screenshot (7076 bytes)
Initial reward (buggy vs gold): 0.9847

PHASE 3: Agent applying fix (simulated)
Final reward (fixed vs gold): 1.0000

RESULTS
Initial reward (buggy):  0.9847
Final reward (fixed):    1.0000
Improvement:             0.0153
SUCCESS: Visual bug appears to be fixed!
```

### Desktop Mode

For larger viewport testing (1280x720):

```bash
CHROME_DESKTOP_MODE=1 docker compose run runner python run_demo.py
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CDP_URL` | `http://android:9224` | Chrome DevTools Protocol endpoint |
| `CHROME_DESKTOP_MODE` | `0` | Set to `1` for desktop viewport (1280x720) |
| `DOCKER_NETWORK` | `swe-rl_frontend-rl-net` | Docker network for container communication |

### Docker Compose Services

| Service | Purpose |
|---------|---------|
| `android` | Android emulator with Chrome and CDP bridge |
| `runner` | RL agent orchestration and reward computation |
| `chartjs-task` | Pre-built Chart.js task container |

---

## Project Structure

```
SWE-RL/
├── docker-compose.yml              # Container orchestration
├── README.md                       # This file
│
├── android_world/                  # Android emulator container
│   ├── Dockerfile                  # Emulator image build
│   ├── requirements.txt            # Python dependencies
│   └── docker_setup/
│       ├── start_emu_headless.sh   # Emulator boot script
│       └── s6/                     # Service supervision
│           ├── emulator/run        # Emulator service
│           ├── android_world/run   # API server service
│           └── cdp-bridge/run      # CDP network bridge
│
├── frontend-rl/                    # RL environment
│   ├── Dockerfile                  # Runner image build
│   ├── run_demo.py                 # Demo entry point
│   ├── pyproject.toml              # Python package config
│   └── frontend_rl/
│       ├── env.py                  # FrontendEnv class
│       ├── browser/
│       │   └── cdp_client.py       # Chrome DevTools client
│       ├── rewards/
│       │   └── visual.py           # SSIM reward function
│       └── tasks/
│           └── loader.py           # SWE-bench task loader
│
├── frontend-rl/tasks/              # Task definitions
│   └── chartjs/
│       ├── Dockerfile              # Chart.js task container
│       ├── test.html               # Buggy version
│       └── test_fixed.html         # Gold reference
│
└── prime_environments/             # Extended benchmark suite
    └── environments/               # 90+ RL environments
        └── androidworld/           # Mobile automation benchmark
```

---

## Key Components

### FrontendEnv (`frontend_rl/env.py`)

The main RL environment class following the Gymnasium interface:

```python
from frontend_rl.env import FrontendEnv

env = FrontendEnv(cdp_url="http://android:9224")

# Reset with a task configuration
obs = await env.reset({
    "image": "chartjs-task:latest",
    "port": 8080,
    "instance_id": "chartjs__Chart.js-8650"
})

# Agent takes an action (e.g., file edit)
obs, reward, done, info = await env.step({
    "type": "write_file",
    "path": "/app/src/chart.js",
    "content": "..."
})

# Reward is SSIM similarity to gold screenshot
print(f"Visual reward: {reward}")
```

### CDPClient (`frontend_rl/browser/cdp_client.py`)

Async Chrome DevTools Protocol client with robust retry logic:

```python
from frontend_rl.browser.cdp_client import CDPClient

async with CDPClient("http://android:9224") as cdp:
    # Navigate to URL
    await cdp.send("Page.navigate", {"url": "http://task:8080"})

    # Capture screenshot
    result = await cdp.send("Page.captureScreenshot", {"format": "png"})
    screenshot_b64 = result["data"]

    # Set desktop viewport
    await cdp.set_desktop_mode(width=1280, height=720)
```

### Visual Reward (`frontend_rl/rewards/visual.py`)

SSIM-based screenshot comparison:

```python
from frontend_rl.rewards.visual import compute_screenshot_similarity

# Compare two base64-encoded screenshots
similarity = compute_screenshot_similarity(gold_b64, current_b64)
# Returns 0.0 (completely different) to 1.0 (identical)
```

---

## Creating a New RL Environment from SWE-bench Multimodal

This guide walks you through creating a new visual RL task from the SWE-bench Multimodal dataset.

### Step 1: Browse SWE-bench Multimodal Tasks

**Visit the dataset:**
- Website: https://www.swebench.com/multimodal
- Hugging Face: https://huggingface.co/datasets/princeton-nlp/SWE-bench_Multimodal

**Download the dataset:**
```bash
# Using Hugging Face datasets
pip install datasets

# Load in Python
from datasets import load_dataset
dataset = load_dataset("princeton-nlp/SWE-bench_Multimodal")

# Browse available instances
for item in dataset["test"]:
    print(f"{item['instance_id']}: {item['problem_statement'][:100]}...")
```

**Dataset fields:**
| Field | Description |
|-------|-------------|
| `instance_id` | Unique ID (e.g., `chartjs__Chart.js-8650`) |
| `repo` | GitHub repo (e.g., `chartjs/Chart.js`) |
| `base_commit` | Commit SHA with the bug |
| `problem_statement` | GitHub issue description |
| `patch` | Git patch that fixes the bug |
| `test_patch` | Test additions for verification |
| `hints_text` | Developer hints (if available) |

### Step 2: Select a Task

Choose a task with clear visual symptoms. Good candidates have:
- Rendering issues (clipping, overflow, alignment)
- Layout bugs (spacing, sizing, positioning)
- Visual regressions (colors, fonts, animations)
- Chart/graph display problems

**Example: Finding Chart.js visual bugs**
```python
from datasets import load_dataset

dataset = load_dataset("princeton-nlp/SWE-bench_Multimodal")

# Filter for Chart.js
chartjs_issues = [
    item for item in dataset["test"]
    if "Chart.js" in item["instance_id"]
]

for issue in chartjs_issues:
    print(f"\n{'='*60}")
    print(f"ID: {issue['instance_id']}")
    print(f"Commit: {issue['base_commit'][:8]}")
    print(f"Problem: {issue['problem_statement'][:200]}...")
```

### Step 3: Understand the Bug

Once you've selected a task, analyze it:

```python
# Get specific instance
instance = next(
    i for i in dataset["test"]
    if i["instance_id"] == "chartjs__Chart.js-8650"
)

print("Repository:", instance["repo"])
print("Base Commit:", instance["base_commit"])
print("\nProblem Statement:")
print(instance["problem_statement"])
print("\nPatch (the fix):")
print(instance["patch"])
```

**Key information to extract:**
1. **Repo URL**: `https://github.com/{repo}`
2. **Buggy commit**: `base_commit` (checkout this to reproduce bug)
3. **Fixed commit**: Apply `patch` to get working version
4. **Visual symptom**: Read `problem_statement` for what to look for

### Step 4: Create Task Directory Structure

```bash
# Create directory for your task
mkdir -p frontend-rl/tasks/YOUR_LIBRARY
cd frontend-rl/tasks/YOUR_LIBRARY

# You'll create these files:
# ├── Dockerfile          # Build the buggy environment
# ├── test.html           # HTML that demonstrates the bug
# └── test_fixed.html     # HTML that shows correct behavior
```

### Step 5: Create the Dockerfile

```dockerfile
# frontend-rl/tasks/YOUR_LIBRARY/Dockerfile

FROM node:18-slim
WORKDIR /app

# Install git and build tools
RUN apt-get update && apt-get install -y git python3 && rm -rf /var/lib/apt/lists/*

# Clone repository (full clone needed to checkout specific commits)
RUN git clone https://github.com/OWNER/REPO.git
WORKDIR /app/REPO

# Checkout the BUGGY commit (base_commit from SWE-bench)
RUN git checkout BUGGY_COMMIT_SHA

# Install dependencies and build
RUN npm install
RUN npm run build

# Copy test HTML files
WORKDIR /app
COPY test.html /app/test.html
COPY test_fixed.html /app/test_fixed.html

# Serve on port 8080
EXPOSE 8080
CMD ["python3", "-m", "http.server", "8080"]
```

**Replace placeholders:**
- `OWNER/REPO`: e.g., `chartjs/Chart.js`
- `BUGGY_COMMIT_SHA`: The `base_commit` from the dataset

### Step 6: Create Test HTML Files

**test.html** (demonstrates the bug):
```html
<!DOCTYPE html>
<html>
<head>
    <title>Bug Demo</title>
    <!-- Include the BUGGY version of the library -->
    <script src="/app/REPO/dist/library.min.js"></script>
</head>
<body>
    <div id="container" style="width: 800px; height: 400px;">
        <!-- Your test case that triggers the visual bug -->
    </div>
    <script>
        // JavaScript that reproduces the bug
        // Copy from the GitHub issue or create minimal repro
    </script>
</body>
</html>
```

**test_fixed.html** (gold reference):
```html
<!DOCTYPE html>
<html>
<head>
    <title>Fixed Demo</title>
    <!-- Same as test.html but with the fix applied -->
    <script src="/app/REPO/dist/library.min.js"></script>
</head>
<body>
    <div id="container" style="width: 800px; height: 400px;">
        <!-- Same container -->
    </div>
    <script>
        // Same code, but include the workaround or fix
        // Or link to a separately-built fixed version
    </script>
</body>
</html>
```

**Tip**: For the fixed version, you can either:
1. Apply the `patch` from SWE-bench and rebuild
2. Use a workaround in HTML/JS that achieves the correct visual result
3. Build a separate Docker image with the fixed commit

### Step 7: Register in docker-compose.yml

```yaml
# Add to docker-compose.yml

services:
  # ... existing services ...

  your-library-task:
    build: ./frontend-rl/tasks/YOUR_LIBRARY
    image: your-library-task:latest
```

### Step 8: Update Task Configuration

**Option A: Hardcode in run_demo.py**
```python
# In run_demo.py
task_config = {
    "instance_id": "owner__repo-issue_number",
    "image": "your-library-task:latest",
    "port": 8080,
}
```

**Option B: Use the task loader**
```python
# In frontend_rl/tasks/loader.py, add:
TASK_REGISTRY = {
    "chartjs__Chart.js-8650": {
        "image": "chartjs-task:latest",
        "port": 8080,
        "test_url": "/test.html",
        "gold_url": "/test_fixed.html",
    },
    "your__library-1234": {
        "image": "your-library-task:latest",
        "port": 8080,
        "test_url": "/test.html",
        "gold_url": "/test_fixed.html",
    },
}
```

### Step 9: Build and Test

```bash
# Build your new task container
docker compose build your-library-task

# Build all containers if needed
docker compose build

# Run the demo with your task
docker compose run runner python run_demo.py

# Or modify run_demo.py to use your task config
```

### Step 10: Validate Visual Difference

A good task should have:
- **SSIM < 1.0** when comparing buggy to gold (visual difference exists)
- **SSIM = 1.0** when comparing gold to gold (sanity check)
- **Visible difference** when you look at the screenshots

```python
# Quick validation script
from frontend_rl.rewards.visual import compute_screenshot_similarity

# These should be different (< 1.0)
buggy_vs_gold = compute_screenshot_similarity(buggy_b64, gold_b64)
print(f"Buggy vs Gold: {buggy_vs_gold}")  # Should be < 0.99

# This should be identical (= 1.0)
gold_vs_gold = compute_screenshot_similarity(gold_b64, gold_b64)
print(f"Gold vs Gold: {gold_vs_gold}")  # Should be 1.0
```

---

### Example: Complete D3.js Task

Here's a complete example for a hypothetical D3.js visualization bug:

**1. Find the task:**
```python
# instance_id: d3__d3-7234
# repo: d3/d3
# base_commit: abc123...
# problem: "Axis labels overlap on small viewports"
```

**2. Create `frontend-rl/tasks/d3-axis/Dockerfile`:**
```dockerfile
FROM node:18-slim
WORKDIR /app
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/d3/d3.git
WORKDIR /app/d3
RUN git checkout abc123
RUN npm install && npm run build
WORKDIR /app
COPY test.html test_fixed.html /app/
EXPOSE 8080
CMD ["python3", "-m", "http.server", "8080"]
```

**3. Create `test.html`:**
```html
<!DOCTYPE html>
<html>
<head>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        #chart { width: 300px; height: 200px; }
    </style>
</head>
<body>
    <div id="chart"></div>
    <script>
        // Minimal repro of axis overlap bug
        const svg = d3.select("#chart").append("svg")
            .attr("width", 300).attr("height", 200);

        const xScale = d3.scaleLinear()
            .domain([0, 1000000])
            .range([0, 280]);

        svg.append("g")
            .attr("transform", "translate(10, 180)")
            .call(d3.axisBottom(xScale));
    </script>
</body>
</html>
```

**4. Create `test_fixed.html`:**
```html
<!-- Same as above but with the fix: -->
<script>
    // ...
    svg.append("g")
        .attr("transform", "translate(10, 180)")
        .call(d3.axisBottom(xScale).ticks(5));  // Limit ticks to prevent overlap
</script>
```

**5. Add to `docker-compose.yml`:**
```yaml
services:
  d3-axis-task:
    build: ./frontend-rl/tasks/d3-axis
    image: d3-axis-task:latest
```

**6. Test:**
```bash
docker compose build d3-axis-task
docker compose run runner python run_demo.py  # (after updating config)
```

---

## Adding New Tasks (Quick Reference)

For simple cases, here's the minimal checklist:

1. **Create task directory:**
```bash
mkdir -p frontend-rl/tasks/my-library
```

2. **Add Dockerfile:**
```dockerfile
FROM node:18-slim
WORKDIR /app

# Clone and checkout buggy commit
RUN git clone https://github.com/org/my-library.git
WORKDIR /app/my-library
RUN git checkout <buggy-commit-sha>
RUN npm install && npm run build

# Serve the test page
EXPOSE 8080
CMD ["npx", "http-server", "-p", "8080"]
```

3. **Add test HTML files:**
- `test.html` - Demonstrates the bug
- `test_fixed.html` - Shows correct behavior (gold reference)

4. **Register in docker-compose.yml:**
```yaml
services:
  my-library-task:
    build: ./frontend-rl/tasks/my-library
    image: my-library-task:latest
```

---

## Debugging

### Check Container Status
```bash
docker compose ps
```

### View Android Logs
```bash
docker logs android-world 2>&1 | tail -50
```

### Test CDP Connection
```bash
curl -s -H "Host: localhost" http://localhost:9224/json/version
```

### Restart Chrome
```bash
docker exec android-world adb shell "am force-stop com.android.chrome"
docker exec android-world adb shell "am start -n com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity"
```

### Re-establish CDP Bridge
```bash
docker exec android-world adb forward tcp:9222 localabstract:chrome_devtools_remote
```

---

## Research Context

### Integration with Prime Environments

SWE-RL is built on [Prime Environments](https://github.com/PrimeIntellect-ai/prime-environments), a unified framework for RL environment design and agent evaluation. This provides:

- Standardized environment interfaces
- 90+ integrated benchmarks across domains
- Automated evaluation infrastructure
- Support for multi-turn, tool-based agents

### AndroidWorld Benchmark

The Android emulator infrastructure leverages Google Research's [AndroidWorld](https://github.com/google-research/android_world) benchmark:

- 116 hand-crafted tasks across 20 real Android apps
- Dynamic task instantiation with millions of variations
- Durable reward signals for reliable evaluation

### SWE-bench Multimodal Dataset

Tasks are sourced from [SWE-bench Multimodal](https://www.swebench.com/multimodal):

- 617 real GitHub issues from 17 JavaScript repositories
- Visual artifacts (screenshots) for before/after comparison
- Ground-truth patches from actual bug fixes

---

## Future Directions

- **Multi-step reasoning**: Train agents to diagnose, plan, and iteratively fix bugs
- **Cross-browser testing**: Extend to Firefox, Safari viewport emulation
- **Component-level rewards**: Identify which specific UI elements are broken
- **Natural language feedback**: Combine visual rewards with LLM-based code review
- **Curriculum learning**: Progress from simple CSS fixes to complex rendering bugs

---

## Citation

If you use SWE-RL in your research, please cite:

```bibtex
@software{swe-rl,
  title = {SWE-RL: Visual Reinforcement Learning for Frontend Bug Fixing},
  year = {2025},
  url = {https://github.com/anthropics/swe-rl}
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
- The open-source maintainers of Chart.js, D3, and other frontend libraries
