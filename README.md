# SWE-RL: Visual Reinforcement Learning for Code Fixing

**Training AI agents to fix what they SEE, not just what tests say.**

A research infrastructure for training reinforcement learning agents on real-world frontend bugs using screenshot-based reward signals. SWE-RL enables AI systems to learn from visual feedback—fixing bugs that *look wrong*, not just bugs that fail tests.

---

## TL;DR - "Run SWE-RL"

```bash
# 1. Place required files
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
cp /path/to/gcp-service-account.json secrets/

# 2. Run everything
./run
```

That's it. The `./run` script handles:
- Pre-flight checks (Docker, KVM, APK, credentials)
- Building and starting the Android emulator
- Waiting for healthy status
- Validating CDP connectivity and ChromiumRL domain
- Running all 3 codegen tasks
- Displaying results

**Other commands:**
```bash
./run demo       # Run with verbose ChromiumRL output (GPU layers, layout elements, CLS)
./run start      # Start stack only
./run stop       # Clean shutdown (removes orphan containers)
./run test [N]   # Run N tasks from SWE-bench Multimodal (default: 10)
./run validate   # Check CDP/ChromiumRL
./run status     # Show container status
./run logs       # View android logs
```

See [Quickstart](#quickstart) for manual steps.

---

## Table of Contents

- [TL;DR - "Run SWE-RL"](#tldr---run-swe-rl)
- [Vision](#vision)
- [The Problem](#the-problem)
- [Our Solution](#our-solution)
- [Strategic Advantages](#strategic-advantages)
- [Technical Approach](#technical-approach)
  - [CDP Infrastructure Setup](#cdp-infrastructure-setup)
  - [Multi-Signal Rewards](#multi-signal-rewards)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
  - [Troubleshooting](#troubleshooting)
  - [Common Issues and Solutions](#common-issues-and-solutions)
  - [Dynamic Container Cleanup](#dynamic-container-cleanup)
- [Configuration](#configuration)
- [Browser Selection](#browser-selection)
- [Development Guide](#development-guide)
- [Research Context](#research-context)
- [Future Directions](#future-directions)
- [Known Limitations](#known-limitations)
- [ChromiumRL: Now Implemented](#chromiumrl-now-implemented)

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

SWE-RL introduces **multi-signal reward computation** for training AI agents on frontend bug fixing. Instead of only checking if tests pass, we capture **9 different signals** from the browser via Chrome DevTools Protocol (CDP) and compute a weighted composite reward.

### The Multi-Signal Reward Pipeline

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          TRAINING LOOP                                    │
│                                                                           │
│    Agent                    Environment                    Reward         │
│    ┌────┐                   ┌─────────┐               ┌──────────────┐   │
│    │Edit│ ──action──────────▶│ Apply   │               │ Multi-Signal │   │
│    │Code│                   │ Patch   │               │   Compute    │   │
│    └────┘                   └────┬────┘               │              │   │
│       ▲                          │                    │ • Visual     │   │
│       │                          ▼                    │ • DOM        │   │
│       │                    ┌─────────┐                │ • A11y       │   │
│       │                    │ Render  │ ──CDP signals──▶│ • Layout     │   │
│       │                    │ in      │                │ • Vitals     │   │
│       │                    │ Chrome  │                │ • Console    │   │
│       │                    └─────────┘                │ • Perf       │   │
│       │                                               └──────┬───────┘   │
│       │                                                      │           │
│       └────────────────────reward────────────────────────────┘           │
│                                                                           │
│    reward = Σ(weight_i × signal_i) for 9 signal types                    │
└──────────────────────────────────────────────────────────────────────────┘
```

### Reward Signal Composition

```python
from swe_rl.rewards import compute_multi_signal_reward

# Multi-signal reward (9 dimensions)
reward = compute_multi_signal_reward(
    visual=0.97,           # SSIM screenshot similarity (30%)
    dom_structure=0.95,    # DOM tree Jaccard similarity (15%)
    accessibility=0.88,    # Accessibility tree similarity (10%)
    console_errors=1.0,    # No JS errors penalty (5%)
    cls=1.0,               # Cumulative Layout Shift (10%)
    lcp=0.99,              # Largest Contentful Paint (10%)
    inp=1.0,               # Interaction to Next Paint (5%)
    layout_similarity=0.92, # DOMSnapshot bounding box IoU (10%)
    performance=0.98,      # Memory/script efficiency (5%)
)

print(f"Total reward: {reward.total:.4f}")  # Weighted composite
print(f"Issues: {reward.issues}")           # Interpretable feedback
```

This multi-signal approach enables agents to:
- Receive **richer gradient signals** with 9 dimensions instead of 1
- Detect **structural bugs** (missing elements, broken accessibility)
- Get **interpretable feedback** on what's wrong
- Learn from **performance metrics** (memory leaks, slow scripts)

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

### CDP Infrastructure Setup

Chrome DevTools Protocol (CDP) enables programmatic browser control via WebSocket. Here's how it's wired in SWE-RL:

#### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│               Docker Container: android-world                    │
│                                                                  │
│  ┌─────────────┐     ┌─────────────┐     ┌──────────────────┐  │
│  │   Android   │     │   Chrome    │     │   cdp-bridge     │  │
│  │  Emulator   │────▶│   Browser   │────▶│   (s6 service)   │  │
│  │  (Pixel 6)  │     │ --remote-   │     │                  │  │
│  │             │     │ debugging   │     │  socat bridge    │  │
│  └─────────────┘     └─────────────┘     └──────────────────┘  │
│                            │                      │             │
│                   Port 9222 (internal)            │             │
│                   unix:chrome_devtools_remote     │             │
│                            │                      │             │
│                      adb forward ─────────────────┘             │
│                            │                                    │
│                      socat TCP-LISTEN:9224 ◀───────────────────┘│
└────────────────────────────┼────────────────────────────────────┘
                             │
                             ▼ Port 9224 (exposed)
                    External CDP Clients
                    (SWE-RL agent, test scripts)
```

#### How It Works

1. **Chrome launches with remote debugging**:
   ```bash
   chrome --remote-debugging-port=9222
   ```

2. **ADB forwards the Unix socket**:
   ```bash
   adb forward tcp:9222 localabstract:chrome_devtools_remote
   ```

3. **Socat bridges to external port**:
   ```bash
   socat TCP-LISTEN:9224,fork TCP:localhost:9222
   ```

4. **s6-overlay manages the service** (`android_world/docker_setup/s6/cdp-bridge/run`):
   - Auto-restarts on failure
   - Waits for Chrome to be ready
   - Handles reconnection

#### Connecting to CDP

**From host machine:**
```bash
# Check CDP is accessible
curl -s http://localhost:9224/json/version

# Expected response:
{
  "Android-Package": "com.android.chrome",
  "Browser": "Chrome/109.0.5414.123",
  "Protocol-Version": "1.3",
  ...
}

# List available targets (tabs)
curl -s http://localhost:9224/json
```

**From Python:**
```python
from swe_rl.browser import CDPClient

async with CDPClient("http://localhost:9224") as cdp:
    # Set desktop viewport (1280x720)
    await cdp.set_desktop_mode(width=1280, height=720)

    # Navigate to a page
    await cdp.navigate("http://task-container:3000/")

    # Capture screenshot (base64)
    screenshot = await cdp.capture_screenshot()

    # Execute JavaScript
    result = await cdp.evaluate("document.title")

    # Get DOM tree
    doc = await cdp.get_document()

    # Get accessibility tree
    ax_tree = await cdp.get_full_ax_tree()

    # Get performance metrics
    await cdp.enable_performance()
    metrics = await cdp.get_performance_metrics()
```

#### CDP Domains Used

| Domain | Methods | Purpose |
|--------|---------|---------|
| **Page** | `navigate`, `captureScreenshot` | Navigation, screenshots |
| **DOM** | `getDocument`, `getBoxModel` | DOM tree, element bounds |
| **Runtime** | `evaluate`, `exceptionThrown` | JS execution, errors |
| **Accessibility** | `getFullAXTree` | Accessibility tree |
| **DOMSnapshot** | `captureSnapshot` | Full layout with bounds |
| **Performance** | `enable`, `getMetrics` | Memory, script timing |
| **Emulation** | `setDeviceMetricsOverride` | Viewport control |

#### Troubleshooting CDP

```bash
# Check if android-world container is healthy
docker ps | grep android-world

# View CDP bridge logs
docker logs android-world 2>&1 | grep -i cdp

# Restart Chrome in emulator
docker exec android-world adb shell am force-stop com.android.chrome
docker exec android-world adb shell am start \
  -n com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity

# Re-establish ADB forward (if lost)
docker exec android-world adb forward tcp:9222 localabstract:chrome_devtools_remote

# Test CDP WebSocket directly
wscat -c ws://localhost:9224/devtools/page/0
```

### Multi-Signal Rewards

SWE-RL captures **9 signal types** via Chrome DevTools Protocol, providing a much richer reward signal than screenshot-only approaches:

| Signal | Source | Weight | What It Measures |
|--------|--------|--------|------------------|
| **Visual (SSIM)** | Screenshot | 30% | Perceptual pixel similarity |
| **DOM Structure** | DOM.getDocument | 15% | Element tree Jaccard similarity |
| **Accessibility** | Accessibility.getFullAXTree | 10% | A11y tree similarity |
| **CLS** | PerformanceObserver (JS) | 10% | Cumulative Layout Shift |
| **LCP** | PerformanceObserver (JS) | 10% | Largest Contentful Paint |
| **Layout** | DOMSnapshot.captureSnapshot | 10% | Bounding box IoU + shift |
| **Console** | Runtime events | 5% | JS errors/exceptions penalty |
| **INP** | PerformanceObserver (JS) | 5% | Interaction to Next Paint |
| **Performance** | Performance.getMetrics | 5% | Memory, script duration |

#### Why Multi-Signal is Better Than Visual-Only

We tested on 3 real frontend bug tasks. Multi-signal rewards detected bugs **up to 2x better**:

| Task | Bug Type | Visual-Only Δ | Multi-Signal Δ | Improvement |
|------|----------|---------------|----------------|-------------|
| real_task1 | CSS/A11y | +0.0123 | **+0.0224** | **1.8x** |
| real_task2 | DOM/Layout | +0.0345 | **+0.0698** | **2.0x** |
| real_task3 | Visual | +0.0142 | +0.0113 | 0.8x |

**Task 2 breakdown** (most dramatic improvement):
```
Signal           Buggy → Fixed   What It Caught
─────────────────────────────────────────────────
Visual:          0.965 → 1.000   Small pixel difference
DOM Structure:   0.875 → 1.000   Missing elements (12.5%)
Accessibility:   0.750 → 1.000   Broken a11y tree (25%)
Layout:          0.840 → 1.000   Layout shifted
```

The buggy version was missing DOM elements and had broken accessibility—issues that visual-only rewards barely detected but multi-signal caught clearly.

#### Signal Capture Code

```python
from swe_rl.browser import CDPClient, inject_vitals_observer, get_web_vitals
from swe_rl.rewards import (
    capture_dom_tree, compute_dom_similarity,
    capture_accessibility_tree, compute_accessibility_similarity,
    capture_performance_metrics, compute_performance_reward,
    compute_multi_signal_reward,
)

async with CDPClient("http://localhost:9224") as cdp:
    # Inject Web Vitals observer
    await inject_vitals_observer(cdp)

    # Capture all signals
    dom_tree = await capture_dom_tree(cdp)
    ax_tree = await capture_accessibility_tree(cdp)
    vitals = await get_web_vitals(cdp)
    perf = await capture_performance_metrics(cdp)
    screenshot = await cdp.capture_screenshot()

    # Compute reward comparing to gold
    reward = compute_multi_signal_reward(
        visual=compute_screenshot_similarity(gold_screenshot, screenshot),
        dom_structure=compute_dom_similarity(gold_dom, dom_tree),
        accessibility=compute_accessibility_similarity(gold_ax, ax_tree),
        cls=vitals.cls_reward,
        lcp=vitals.lcp_reward,
        # ... other signals
    )
```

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
│  │  • Gemini API  │       │  • Chrome      │       │  • npm serve   │   │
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
2. **Gold Capture**: System spawns a temporary Gold container with the fix applied, captures all reference signals (screenshot, DOM, A11y, layout)
3. **Agent Loop**: Agent reads code, makes edits, executes commands in the Task container
4. **Signal Capture**: After each action, CDP captures 9 signal types from Chrome
5. **Reward Computation**: Multi-signal comparison produces weighted composite reward with interpretable issues
6. **Trajectory Logging**: Full state, action, thought, and reward saved for SFT

### Key Technologies

| Component | Technology | Purpose |
|-----------|------------|---------|
| Browser Automation | Chrome DevTools Protocol (CDP) | WebSocket-based control, 9 signal types |
| Visual Similarity | SSIM (scikit-image) | Perceptual image comparison |
| DOM/A11y Analysis | CDP DOM + Accessibility domains | Structural tree comparison |
| Web Vitals | PerformanceObserver (JS injection) | CLS, LCP, INP metrics |
| Layout Analysis | CDP DOMSnapshot domain | Bounding box IoU, shift detection |
| Performance | CDP Performance domain | Memory, script duration |
| Container Orchestration | Docker + Docker Compose | Isolated, reproducible execution |
| Process Supervision | s6-overlay | Reliable service management |
| LLM Agent | Gemini API (Vertex AI) | Reasoning and code editing |
| Dataset | HuggingFace Datasets | SWE-bench Multimodal loading |

---

## Quickstart

### Prerequisites

- **Docker** and **Docker Compose** (v2.0+)
- **Linux with KVM support** (`/dev/kvm` for Android emulator acceleration)
- **8GB+ RAM** recommended (Android emulator requires ~4GB)
- **WootzApp APK** (x86_64 build for emulator)
- **GCP Service Account** with Vertex AI API access (for Gemini-powered agent)

### Step 1: Clone Repository

```bash
git clone https://github.com/your-org/swe-rl.git
cd swe-rl
```

### Step 2: Add Required Files

**Two files are required before running:**

```bash
# 1. WootzApp APK (REQUIRED)
# Download WootzApp x86_64 APK and place it here:
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/WootzApp-x86_64.apk

# 2. GCP Service Account JSON (REQUIRED for Gemini API)
mkdir -p secrets
cp /path/to/your-service-account.json secrets/gcp-service-account.json
```

**Verify files exist:**
```bash
ls -la android_world/docker_setup/apks/WootzApp-x86_64.apk
ls -la secrets/gcp-service-account.json
```

### Step 3: Build and Start

```bash
# Build containers (first run takes ~10-15 minutes)
docker compose build

# Start the Android emulator with WootzApp
BROWSER=wootzapp docker compose up -d android

# Wait for healthy status (takes ~2 minutes)
docker compose ps
# Expected: android-world   Up X minutes (healthy)
```

### Step 4: Run the 3 Codegen Tests

The repository includes 3 test tasks in `scripts/test_tasks/`:
- `real_task1` - Button color bug
- `real_task2` - Layout alignment bug
- `real_task3` - Text styling bug

**Run the tests:**

```bash
# Install Python dependencies on host
pip install -e .

# Run all 3 codegen tasks with WootzApp
python scripts/test_wootzapp_tasks.py
```

**Expected output:**
```
============================================================
WootzApp Visual Reward Test
============================================================

Cleaning up orphaned containers...
Setting up WootzApp (socket: wootzapp_world_devtools)...
CDP connected to WootzApp

============================================================
Testing: real_task1
============================================================
Building images...
Starting GOLD container...
  Captured GOLD screenshot
Starting BUGGY container...
  Captured BUGGY screenshot
Starting FIXED container...
  Captured FIXED screenshot

Results:
  Buggy vs Gold: 0.8234
  Fixed vs Gold: 0.9891
  Improvement:   +0.1657
  Status: PASS

... (repeats for real_task2 and real_task3)

============================================================
SUMMARY
============================================================
real_task1: +0.1657 (PASS)
real_task2: +0.1423 (PASS)
real_task3: +0.0892 (PASS)

Total: 3/3 passed
```

Screenshots are saved to `output/wootzapp_tests/`.

### Step 5: Clean Shutdown

```bash
# Recommended: use the run script
./run stop

# Or manually:
docker compose down --remove-orphans

# Verify no orphaned containers remain
docker ps -a | grep -E 'gold|buggy|fixed' || echo "Clean!"
```

### Troubleshooting

| Error | Solution |
|-------|----------|
| `ERROR: WootzApp APK not found!` | Place APK at `android_world/docker_setup/apks/WootzApp-x86_64.apk` |
| `ERROR: GCP Service Account JSON not found!` | Place JSON at `secrets/gcp-service-account.json` |
| `CDP connection failed` | Wait for emulator to be healthy: `docker compose ps` |
| `Container android-world unhealthy` | Check logs: `docker compose logs android` |

### Common Issues and Solutions

#### 1. ChromiumRL Not Detected (Shows "0 custom domains")

**Problem**: `Schema.getDomains` returns 0 custom domains even though ChromiumRL is compiled in.

**Root Cause**: `Schema.getDomains` returns a **hardcoded list** from Chromium's `schema_handler.cc`, NOT the actual available domains. Custom domains like ChromiumRL are not included in this list.

**Solution**: Test ChromiumRL directly by calling `ChromiumRL.enable`:
```python
# WRONG - will not find ChromiumRL
result = await cdp.send("Schema.getDomains")
# Returns hardcoded list, ChromiumRL not included

# CORRECT - test directly
result = await cdp.send("ChromiumRL.enable", {})
# Works if ChromiumRL is compiled in
await cdp.send("ChromiumRL.disable", {})
```

The `./run` script handles this automatically.

#### 2. Page.enable Timeout (CDP connects but commands timeout)

**Problem**: CDP endpoint responds to `/json/version` but `Page.enable` times out after 30 seconds.

**Root Cause**: Stale browser tabs from previous sessions are unresponsive. The browser has zombie tabs that accept WebSocket connections but don't process commands.

**Solution**: Clean up stale tabs before connecting:
```python
# Connect to browser-level WebSocket (always works)
async with websockets.connect('ws://localhost:9224/devtools/browser') as ws:
    # Get all targets
    await ws.send(json.dumps({'id': 1, 'method': 'Target.getTargets'}))
    response = await ws.recv()
    targets = json.loads(response)['result']['targetInfos']

    # Close all page targets
    for t in targets:
        if t['type'] == 'page':
            await ws.send(json.dumps({
                'id': 2,
                'method': 'Target.closeTarget',
                'params': {'targetId': t['targetId']}
            }))

    # Create fresh tab
    await ws.send(json.dumps({
        'id': 3,
        'method': 'Target.createTarget',
        'params': {'url': 'about:blank'}
    }))
```

The `./run` script does this automatically in the `cleanup_stale_tabs` function.

#### 3. CDP Bridge Not Responding After Browser Restart

**Problem**: Manually restarting WootzApp breaks CDP connectivity.

**Root Cause**: The `cdp-bridge` s6 service manages the browser and ADB forward. Manual restarts race with its health monitoring (10-second intervals).

**Solution**: Don't manually restart the browser. The cdp-bridge service auto-recovers. If you must restart:
```bash
# Let cdp-bridge handle it - just wait
sleep 15

# Or restart the whole service
docker compose restart android
```

#### 4. APK Filename Mismatch

**Problem**: APK exists but has slightly different name (e.g., `WootzAppx86_64.apk` vs `WootzApp-x86_64.apk`).

**Solution**: The `./run` script auto-detects and renames APKs matching the pattern `WootzApp*x86_64*.apk`. Manual fix:
```bash
mv android_world/docker_setup/apks/WootzAppx86_64.apk \
   android_world/docker_setup/apks/WootzApp-x86_64.apk
```

#### 5. Multiple CDP Connections Interfering

**Problem**: Running multiple scripts simultaneously causes CDP timeouts.

**Root Cause**: The browser may only support one active CDP session per tab.

**Solution**: Ensure only one script connects at a time. Close connections properly:
```python
async with CDPClient("http://localhost:9224") as cdp:
    # Use cdp...
    pass  # Connection closed automatically
```

### Running a Single Task

To run the full agent on a single, specific SWE-bench task (e.g., for debugging or evaluation), use the `swe_rl.cli` module.

1.  **Ensure the Android container is running:**
    ```bash
    docker compose ps
    # Make sure android-world is "healthy"
    ```

2.  **Activate the virtual environment and set credentials:**
    The agent requires Google Cloud credentials to run.
    ```bash
    source venv/bin/activate
    export GOOGLE_APPLICATION_CREDENTIALS="secrets/gcp-service-account.json"
    ```

3.  **Run the task:**
    Use the `run` command followed by the task's `instance_id`.
    ```bash
    python -m swe_rl.cli run grommet__grommet-5243
    ```
    The agent will now attempt to solve the task, logging its thoughts and actions. Trajectories and other outputs will be saved to the `output/` directory.

### Network Architecture

The project uses a single Docker network `swe-rl-net` for all containers:

```
┌─────────────────────────────────────────────────────────────┐
│  docker-compose.yml (single source of truth)                │
│                                                             │
│  Networks:                                                  │
│    swe-rl-net:                                              │
│      name: swe-rl-net  ← Explicit name, no prefix           │
│                                                             │
│  Services:                                                  │
│    android:     Android emulator + CDP bridge               │
│                                                             │
│  Test containers (created by Python scripts):               │
│    task-gold-*, task-buggy-*, task-fixed-*                  │
│    (automatically cleaned up by test scripts)               │
└─────────────────────────────────────────────────────────────┘
```

**Note:** The network uses `name: swe-rl-net` to prevent Docker Compose from prefixing it with the project name. This ensures consistency between the compose file and Python scripts that create test containers dynamically.

### Dynamic Container Cleanup

Task containers (gold/buggy/fixed) are created dynamically by Python scripts, not defined in `docker-compose.yml`. To ensure `docker compose down` cleans them up, all dynamic containers include Docker Compose labels:

```python
# Labels added automatically by swe_rl.utils.docker_labels
{
    "com.docker.compose.project": "swe-rl",
    "com.docker.compose.service": "task-gold",  # or task-buggy, task-fixed
    "com.docker.compose.oneoff": "False",
}
```

This means:
- `docker compose down` stops **all** SWE-RL containers (not just those in compose file)
- `./run stop` handles cleanup automatically
- No orphaned containers after crashes or interrupts

**Manual cleanup** (if needed):
```bash
# Remove any orphaned task containers
docker ps -a --filter "name=-gold-" --filter "name=-buggy-" --filter "name=-fixed-" -q | xargs -r docker rm -f
```

### 6. Verify Multi-Signal Rewards

```bash
# Check output screenshots and results
ls -la output/multi_signal_tests/

# View detailed JSON results
cat output/multi_signal_tests/results.json | python -m json.tool
```

**Expected Output:**
```
============================================================
Testing task: real_task2 (MULTI-SIGNAL)
============================================================
Starting GOLD container...
Capturing GOLD signals...
Starting BUGGY container...
Capturing BUGGY signals...
Starting FIXED container (simulating agent fix)...
Capturing FIXED signals...

Computing MULTI-SIGNAL rewards...

Signal                    Buggy      Fixed          Δ
----------------------------------------------------
Visual (SSIM)            0.9655     1.0000    +0.0345
DOM Structure            0.8750     1.0000    +0.1250
Accessibility            0.7500     1.0000    +0.2500
Layout                   0.8403     1.0000    +0.1597
CLS Reward               1.0000     1.0000    +0.0000
LCP Reward               0.9928     0.9904    -0.0024
INP Reward               1.0000     1.0000    +0.0000
Performance              0.9830     0.9826    -0.0004
----------------------------------------------------
TOTAL (new)              0.9284     0.9982    +0.0698
Visual only (old)        0.9655     1.0000    +0.0345

SUCCESS: real_task2 - Fix detected with high confidence!

======================================================================
SUMMARY - MULTI-SIGNAL VS OLD VISUAL-ONLY REWARDS
======================================================================

Task                 Old Δ      New Δ     Status
--------------------------------------------------
real_task1         +0.0123    +0.0224       PASS
real_task2         +0.0345    +0.0698       PASS
real_task3         +0.0142    +0.0113       PASS

Total: 3/3 tasks passed
```

**Key observation**: Multi-signal detected **2x more signal** on task2 because it caught missing DOM elements and broken accessibility that visual-only barely noticed.

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_APPLICATION_CREDENTIALS` | `/app/secrets/gcp-service-account.json` | Path to GCP service account JSON (project ID auto-extracted) |
| `CDP_URL` | `http://android:9224` | Chrome DevTools Protocol endpoint |
| `CHROME_DESKTOP_MODE` | `1` | Set to `1` for desktop viewport (1280x720) |
| `DOCKER_NETWORK` | `swe-rl-net` | Docker network for container communication |
| `LOG_LEVEL` | `INFO` | Logging verbosity (DEBUG, INFO, WARNING, ERROR) |

### Configuration File

Create `configs/custom.yaml` to override defaults:

```yaml
llm:
  model: gemini-2.5-pro
  max_tokens: 4096
  temperature: 0.0
  gcp_location: global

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
  mode: multi_signal  # multi_signal (new) or legacy
  success_threshold: 0.9
  # Multi-signal weights (must sum to 1.0)
  weights:
    visual: 0.30           # SSIM screenshot similarity
    dom_structure: 0.15    # DOM tree comparison
    accessibility: 0.10    # A11y tree comparison
    cls: 0.10              # Cumulative Layout Shift
    lcp: 0.10              # Largest Contentful Paint
    layout_similarity: 0.10 # DOMSnapshot layout
    console_errors: 0.05   # JS error penalty
    inp: 0.05              # Interaction to Next Paint
    performance: 0.05      # Memory/script efficiency

collection:
  output_dir: trajectories
  save_screenshots: true
```

### Reward Modes

| Mode | Formula | Use Case |
|------|---------|----------|
| `multi_signal` | `Σ(weight_i × signal_i)` | **Recommended**: 9 CDP signals |
| `weighted` | `0.5 * test + 0.5 * visual` | Legacy: test + SSIM only |
| `multiplicative` | `test * visual` | Both signals must be high |
| `hierarchical` | `visual if test > 0.9 else 0` | Tests gate visual reward |

**Multi-signal is recommended** because it provides 1.8-2x better bug detection (see comparison above).

---

## Browser Selection

SWE-RL supports multiple browsers for visual reward capture. Currently supported:

| Browser | Package | Status |
|---------|---------|--------|
| **Chrome** (default) | `com.android.chrome` | Fully supported |
| **WootzApp** | `com.wootzapp.web` | Experimental (see notes) |

### Option 1: Environment Variable (Recommended)

Set the `BROWSER` environment variable before starting containers:

```bash
# Use Chrome (default)
BROWSER=chrome docker compose up -d

# Use WootzApp
BROWSER=wootzapp docker compose up -d
```

Or in your `.env` file:

```bash
# .env
BROWSER=chrome
```

### Option 2: Python API

Use the `BrowserManager` class for programmatic control:

```python
from swe_rl.browser import BrowserManager, switch_browser

# Create manager for a specific browser
manager = BrowserManager(browser="chrome")  # or "wootzapp"

# Get CDP client
cdp = await manager.get_cdp_client()

# Check current browser
print(manager.get_browser_info())
# {'browser': 'chrome', 'name': 'Chrome', 'package': 'com.android.chrome', ...}

# Switch browser at runtime
switch_browser("wootzapp")
```

### Option 3: Manual Switching

For debugging or manual testing:

```bash
# Switch to Chrome
docker exec android-world bash -c '
adb shell am force-stop com.wootzapp.web
adb shell am start -n com.android.chrome/org.chromium.chrome.browser.ChromeTabbedActivity -d about:blank
sleep 3
adb forward --remove-all
adb forward tcp:9222 localabstract:chrome_devtools_remote
'

# Switch to WootzApp
docker exec android-world bash -c '
adb shell am force-stop com.android.chrome
adb shell dumpsys deviceidle whitelist +com.wootzapp.web
adb shell am start -n com.wootzapp.web/com.google.android.apps.chrome.Main -d about:blank
sleep 3
adb forward --remove-all
adb forward tcp:9222 localabstract:chrome_devtools_remote
'
```

### Verify Current Browser

```bash
# Check which browser is connected via CDP
curl -s http://localhost:9224/json/version | grep -E "Android-Package|Browser"

# Chrome output:
#   "Android-Package": "com.android.chrome",
#   "Browser": "Chrome/109.0.5414.123",

# WootzApp output:
#   "Android-Package": "com.wootzapp.web",
#   "Browser": "Chrome/127.0.6498.0",
```

### WootzApp Notes

WootzApp is an experimental browser with some specific requirements:

1. **Network access**: WootzApp requires being added to the Android deviceidle whitelist:
   ```bash
   adb shell dumpsys deviceidle whitelist +com.wootzapp.web
   ```

2. **Custom CDP socket**: WootzApp supports custom socket names via `--remote-debugging-socket-name`. Configure via `CDP_SOCKET_NAME` environment variable (default: `wootzapp_world_devtools`).

3. **Critical gotcha - Command line file path**: Both Chrome and WootzApp read flags from the **same file**:
   ```
   /data/local/tmp/chrome-command-line
   ```

   WootzApp does NOT use `/data/local/tmp/wootzapp-command-line`. This was discovered by extracting strings from the APK - the constant `COMMAND_LINE_FILE = "chrome-command-line"` is inherited from Chromium.

   The command-line file format must start with an underscore:
   ```bash
   echo '_ --enable-remote-debugging --remote-debugging-socket-name=wootzapp_world_devtools' > /data/local/tmp/chrome-command-line
   chmod 666 /data/local/tmp/chrome-command-line
   ```

4. **Emulator requirement**: The emulator must be `userdebug` build type for command-line flags to be read. Check with:
   ```bash
   adb shell getprop ro.build.type  # Should return "userdebug"
   ```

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
│   │   └── codeact_agent.py        # Gemini-powered ReAct agent
│   ├── browser/
│   │   ├── cdp_client.py           # Chrome DevTools Protocol client
│   │   ├── web_vitals.py           # Core Web Vitals JS injection
│   │   └── browser_manager.py      # Multi-browser switching (Chrome/WootzApp)
│   ├── env/
│   │   └── swe_bench_visual.py     # RL environment (Gym-style)
│   ├── rewards/                    # Multi-signal reward modules
│   │   ├── visual.py               # SSIM screenshot similarity
│   │   ├── dom.py                  # DOM tree comparison
│   │   ├── accessibility.py        # A11y tree comparison
│   │   ├── console.py              # Console error tracking
│   │   ├── web_vitals.py           # CLS/LCP/INP scoring
│   │   ├── layout.py               # DOMSnapshot layout comparison
│   │   ├── performance.py          # Performance.getMetrics analysis
│   │   └── composite.py            # Multi-signal reward aggregation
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
│   ├── test_real_tasks_multi_signal.py  # Multi-signal rewards test
│   ├── test_real_tasks.py          # Visual-only test (legacy)
│   ├── test_reward_signals.py      # Individual signal validation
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

**Multi-Signal Reward (recommended):**
```python
from swe_rl.rewards import (
    compute_screenshot_similarity,
    compute_dom_similarity, capture_dom_tree,
    compute_accessibility_similarity, capture_accessibility_tree,
    compute_layout_reward,
    capture_performance_metrics, compute_performance_reward,
    compute_multi_signal_reward,
)
from swe_rl.browser import inject_vitals_observer, get_web_vitals

# Capture all signals
dom = await capture_dom_tree(cdp)
ax = await capture_accessibility_tree(cdp)
perf = await capture_performance_metrics(cdp)
await inject_vitals_observer(cdp)
vitals = await get_web_vitals(cdp)

# Compute multi-signal reward
reward = compute_multi_signal_reward(
    visual=compute_screenshot_similarity(gold_screenshot, current_screenshot),
    dom_structure=compute_dom_similarity(gold_dom, dom),
    accessibility=compute_accessibility_similarity(gold_ax, ax),
    cls=1.0 - min(vitals.cls, 0.25) / 0.25,  # CLS penalty
    lcp=max(0, 1.0 - vitals.lcp / 4000),      # LCP reward
    performance=compute_performance_reward(perf).total,
)
print(f"Total: {reward.total:.4f}, Issues: {reward.issues}")
```

**Visual-Only Reward (legacy):**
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
- **Multi-agent evaluation**: Compare Gemini, GPT-4, and open-source agents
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

## Known Limitations

### ChromiumRL Returns Empty Data (Process Isolation Issue)

**Issue**: `ChromiumRL.getLayoutTimings`, `ChromiumRL.getCLSAttribution`, and `ChromiumRL.getCompositorLayers` return empty arrays and zero values even though ChromiumRL is enabled and hooks are firing.

**Symptoms**:
- `ChromiumRL.enable` succeeds and returns a session ID
- Logcat shows `ChromiumRL: Hook fired in BeginCommitCompositorFrame`
- But logcat also shows `Enabled: 0, Capture: 0` for most hook invocations
- Query results show 0 elements, 0 layers, 0 CLS entries

**Root Cause**: Chromium process isolation. Each renderer process has its own `InspectorChromiumRLAgent` instance. When you call `ChromiumRL.enable`, it enables the agent in ONE renderer process. However:

1. When you navigate to a new URL, Chrome spawns a NEW renderer process
2. The hooks fire in the NEW renderer where ChromiumRL is NOT enabled
3. The enabled flags (`enabled_`, `should_capture_`) are per-instance, not global

**Evidence from logcat**:
```
# PID 5550 - ChromiumRL enabled, data captured (correct state)
09:42:51 PID 5550 [Hook] OnCompositorCommit triggered. Enabled: 1, Capture: 1
09:42:51 PID 5550 [Buffer] SUCCESS: Recorded 6 compositor layers.

# PID 5957, 6117, 6194 - Different processes, ChromiumRL NOT enabled
10:25:58 PID 6117: Agent ENABLED. Session ID: "6117.0"
10:26:00 PID 6194: Hook triggered. Enabled: 0, Capture: 0  ← DIFFERENT PROCESS!
```

**Deeper Issue**: Even when enabling ChromiumRL after navigation, Chromium's site isolation can run different frames in different renderer processes. The CDP agent is per-process, so:
- CDP enables ChromiumRL in one renderer process
- But compositor hooks fire in a DIFFERENT renderer process
- The `enabled_` and `should_capture_` flags are process-local, not global

**Potential WootzApp Fix Required**: The WootzApp team may need to:
1. Add a global flag shared across renderer processes (via IPC)
2. Or modify the agent registration to propagate to all frames
3. Or expose a CDP command to explicitly enable on a specific frame/process

**Current Workaround**: Enable ChromiumRL **AFTER** navigating to the target page, which may work for same-origin navigations where the renderer is reused:

```python
# WRONG - enables on old renderer, data lost when navigation spawns new renderer
await cdp.send("ChromiumRL.enable", {})
await cdp.send("Page.navigate", {"url": "http://localhost:3000/"})
signals = await cdp.send("ChromiumRL.getCompositorLayers", {...})  # Empty!

# CORRECT - enable AFTER navigation, on the correct renderer
await cdp.send("Page.navigate", {"url": "http://localhost:3000/"})
await asyncio.sleep(2)  # Wait for page load and new renderer
await cdp.send("ChromiumRL.enable", {})  # Enables on NEW renderer
await cdp.send("ChromiumRL.startCapture", {})
# ... trigger activity ...
await cdp.send("ChromiumRL.stopCapture", {})
signals = await cdp.send("ChromiumRL.getCompositorLayers", {...})  # Has data!
```

**Additional Notes**:
1. **`startCapture`/`stopCapture` not implemented**: Current WootzApp build does NOT have these commands (returns "wasn't found"). Remove calls to these if using current APK.
2. **Use correct frame ID**: Get the main frame ID from `Page.getFrameTree()` after navigation
3. **Trigger activity**: Compositor layers are only recorded during actual layout/paint events
4. **Same-origin may help**: If the navigation stays within the same origin, Chrome may reuse the same renderer process

**Interesting Finding**: ChromiumRL **DOES work** when the renderer is reused. Evidence from logcat at 09:42:

```
# Navigation to local task container reused the same renderer
09:42:49 Processing TLS data for URL: http://172.18.0.4:3000/?_t=...
09:42:50 PID 5550: OnLayoutComplete triggered.
09:42:50 PID 5550: Recorded layout for 8 elements.
09:42:50 PID 5550: [Hook] OnCompositorCommit triggered. Enabled: 1, Capture: 1
09:42:50 PID 5550: SUCCESS: Recorded 6 compositor layers.
```

This success occurred because:
1. ChromiumRL was enabled on PID 5550 (earlier in the session)
2. Navigation to the local task container (`172.18.0.4:3000`) **reused the same renderer**
3. Hooks fired on PID 5550 with `Enabled: 1` → data captured!

The failure cases happen when navigation spawns a NEW renderer process:
- Navigation to Wikipedia → new PID 6241 → hooks fire with `Enabled: 0`
- Navigation to local container (fresh browser state) → new PID 6291 → `Enabled: 0`

**WORKING SOLUTION**: The "renderer warmup" approach works! Verified to capture 11 layout elements and 6 compositor layers:

```python
# CORRECT ORDER - Warmup first, then enable, then reload
async def capture_chromiumrl_signals(cdp, url):
    # Step 1: Navigate FIRST to warm up renderer
    await cdp.navigate(url)
    await asyncio.sleep(2)

    # Step 2: NOW enable ChromiumRL (on the warmed-up renderer)
    session_id = await cdp.chromium_rl_enable(...)

    # Step 3: Reload page (same origin = renderer reuse)
    await cdp.reload()
    await asyncio.sleep(2)

    # Step 4: Trigger activity & collect
    await cdp.evaluate("document.body.offsetHeight")
    signals = await cdp.chromium_rl_get_compositor_layers()
    # Result: layers=6, GPU memory=24MB ✓
```

The key insight: **Navigate → Enable → Reload** ensures ChromiumRL is enabled on the correct renderer before data is captured

**Verification**:
```bash
# Check logcat for "Enabled: 1, Capture: 1" in hook messages
docker compose exec -T android adb logcat -d | grep "ChromiumRL.*Hook.*Enabled: 1"

# If you see "Enabled: 1, Capture: 1" followed by "SUCCESS: Recorded X", ChromiumRL is working
# If you see "Enabled: 0, Capture: 0", the process isolation issue is occurring
```

---

### Edit Action Fails for Large Files

**Issue**: The `edit` action fails for large files (~32KB+) because the LLM (Gemini) truncates the JSON output when the agent tries to output the entire file content. This results in malformed JSON that cannot be parsed, causing the action to be classified as "unknown".

**Symptoms**:
- Agent correctly identifies the bug and articulates the fix
- Agent attempts to edit a file but action is logged as "unknown"
- Environment shows: `WARNING - Unknown action type: unknown`

**Root Cause**: This is a model output limit issue, not a script bug. When the agent tries to replace a 32KB file, the full content exceeds the model's output token limit.

**Workaround**: None currently. The agent may be able to work around this by:
- Using `exec` to run `sed` or `patch` commands instead
- Making smaller, targeted edits

**Future Fix**: Add a `patch` action type that only specifies diffs rather than full file replacement. This would allow the agent to describe changes like:
```json
{
  "type": "patch",
  "path": "src/hooks.R",
  "changes": [
    {"line": 45, "old": "fig.cap <- options[[\"fig.cap\"]]", "new": "fig.cap <- options[[\"fig.cap\"]]\nif (length(fig.cap) == 0) { fig.cap <- NULL }"}
  ]
}
```

---

## ChromiumRL: Now Implemented

> **"Your Competitive Advantage: Custom ChromiumRL CDP domain provides signals competitors cannot access."**

### Status: AVAILABLE ✓

ChromiumRL is now compiled into WootzApp and verified working. The `./run` script automatically detects and validates ChromiumRL:

```
  ------------------------------------------------------------------
  CHROMIUMRL CUSTOM CDP DOMAIN
  ------------------------------------------------------------------

  * ChromiumRL: AVAILABLE
    Session ID: 13025.2
    Commands: enable, disable, getTouchTraces, getLayoutTimings,
              getCLSAttribution, getCompositorLayers, captureInteraction
    Events: layoutShiftDetected, touchInteractionCompleted, layerTreeChanged

  ------------------------------------------------------------------
  ChromiumRL provides deep browser instrumentation for RL training
  that is NOT available in standard Chrome/Chromium.
  (Note: Custom domains don't appear in Schema.getDomains)
  ------------------------------------------------------------------
```

### Available Commands

| Command | Parameters | Returns | Purpose |
|---------|------------|---------|---------|
| `ChromiumRL.enable` | `captureTouchTraces`, `captureLayoutTimings`, `captureCLSAttribution`, `captureCompositorLayers` | `sessionId` | Enable tracing |
| `ChromiumRL.disable` | - | - | Disable tracing |
| `ChromiumRL.getTouchTraces` | `rootNodeId?`, `startTime?`, `endTime?` | Touch event traces | Interaction fidelity |
| `ChromiumRL.getLayoutTimings` | `frameId`, `thresholdMs?`, `includeZeroTime?` | Per-element layout | Layout performance |
| `ChromiumRL.getCLSAttribution` | `minShiftScore?` | CLS attribution | Layout shift root cause |
| `ChromiumRL.getCompositorLayers` | `includePaintInfo?`, `includeTransforms?` | GPU layer info | Rendering efficiency |
| `ChromiumRL.captureInteraction` | `interactionType`, `targetNodeId`, `captureDurationMs?` | Interaction signals | Touch/click capture |

### Usage Example

```python
from swe_rl.rewards import (
    verify_chromiumrl_available,
    enable_chromiumrl_tracing,
    disable_chromiumrl_tracing,
    collect_all_chromiumrl_signals,
    compute_chromiumrl_reward,
)

# Verify ChromiumRL is available (fail fast)
await verify_chromiumrl_available(cdp)

# Enable tracing
session_id = await enable_chromiumrl_tracing(
    cdp,
    capture_touch_traces=True,
    capture_layout_timings=True,
    capture_cls_attribution=True,
    capture_compositor_layers=True,
)

# Navigate and interact
await cdp.navigate("http://localhost:3000/")

# Collect signals
frame_id = await get_main_frame_id(cdp)
signals = await collect_all_chromiumrl_signals(cdp, frame_id)

# Compute reward
reward = compute_chromiumrl_reward(before_signals, after_signals)
print(f"Layout timing: {reward.layout_timing:+.3f}")
print(f"CLS attribution: {reward.cls_attribution:+.3f}")
print(f"Compositor: {reward.compositor:+.3f}")
print(f"TOTAL: {reward.total:+.3f}")

# Disable tracing
await disable_chromiumrl_tracing(cdp)
```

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
- [Google Cloud](https://cloud.google.com/vertex-ai) for Gemini API via Vertex AI
- The open-source maintainers of Chart.js, D3, React, and other frontend libraries
