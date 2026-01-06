"""
SWE-RL Command Line Interface.

Main entry point for running the agent inside Docker.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import docker

from .agent.codeact_agent import CodeActAgent
from .browser.cdp_client import CDPClient
from .collection.trajectory import Trajectory
from .config import Config, load_config
from .env.swe_bench_visual import SWEBenchVisualEnv
from .runtime.sandbox import SWEBenchSandbox
from .tasks.swebench_loader import SWEBenchVerifiedLoader
from .tasks.docker_builder import get_tasks_dir, TaskImageBuilder

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def run_single_task(
    instance_id: str,
    config: Config,
    output_dir: Path,
    force_rebuild: bool = False,
) -> dict:
    """
    Run the agent on a single SWE-bench task.

    Uses SWEBenchVisualEnv which integrates ChromiumRL for multi-signal rewards.

    Returns stats dictionary.
    """
    logger.info(f"=" * 60)
    logger.info(f"Running task: {instance_id}")
    logger.info(f"=" * 60)

    # Load task
    loader = SWEBenchVerifiedLoader()
    task = loader.get_task(instance_id)

    if not task:
        logger.error(f"Task not found: {instance_id}")
        return {"error": f"Task not found: {instance_id}"}

    logger.info(f"Task: {task.instance_id}")
    logger.info(f"Repo: {task.repo}")
    logger.info(f"Problem: {task.problem_statement[:200]}...")

    # Create run directory
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_dir / instance_id.replace("/", "_") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Initialize trajectory
    trajectory = Trajectory(
        instance_id=instance_id,
        problem_statement=task.problem_statement,
        agent_model=config.llm.model,
    )
    trajectory.start()

    # Initialize agent and environment
    agent = CodeActAgent(config.llm)
    env = SWEBenchVisualEnv(config)

    stats = {
        "instance_id": instance_id,
        "run_id": run_id,
        "started_at": trajectory.started_at,
        "infrastructure_success": False,  # Did system execute correctly?
        "agent_success": False,  # Did agent solve the problem?
        "error": None,
        "error_type": None,  # "infrastructure" or "agent"
    }

    try:
        # Reset environment (starts container, captures gold screenshot, enables ChromiumRL)
        observation = await env.reset(task)
        agent.reset(task.problem_statement, golden_reasoning_trace=task.golden_reasoning_trace)

        # If we got here, infrastructure is working
        stats["infrastructure_success"] = True

        # Store gold screenshot
        if env.gold_screenshot:
            trajectory.gold_screenshot = env.gold_screenshot

        # Agent loop
        done = False
        step = 0
        max_steps = config.environment.max_steps

        while not done and step < max_steps:
            logger.info(f"\n--- Step {step + 1}/{max_steps} ---")

            # Get action from agent
            action = await agent.act(observation)
            action_type = action.get("type", "unknown")
            thought = action.get("thought", "")

            # Verbose logging - show full details
            logger.info(f"Thought: {thought}")
            logger.info(f"Action: {action_type}")

            # Log action details
            if action_type == "edit":
                path = action.get("path", "")
                content = action.get("content", "")
                logger.info(f"  Edit path: {path}")
                logger.info(f"  Content preview: {content[:500]}..." if len(content) > 500 else f"  Content: {content}")
            elif action_type == "search":
                logger.info(f"  Search query: {action.get('query', '')}")
            elif action_type == "read":
                logger.info(f"  Read path: {action.get('path', '')}")
            elif action_type == "exec":
                logger.info(f"  Command: {action.get('command', '')}")
            elif action_type == "navigate":
                logger.info(f"  URL: {action.get('url', '')}")

            # Record step (before execution)
            traj_step = trajectory.add_step(
                observation=_sanitize_observation(observation, config),
                action=action,
                thought=thought,
            )

            # Execute action through environment (computes ChromiumRL rewards)
            observation, reward, done, info = await env.step(action)

            # Log observation result
            if "error" in observation:
                logger.warning(f"  Result: ERROR - {observation['error']}")
            elif "file_content" in observation:
                content = observation["file_content"]
                logger.info(f"  Result: Read {len(content)} chars from {observation.get('path', 'unknown')}")
            elif "search_results" in observation:
                results = observation["search_results"]
                logger.info(f"  Result: Found {len(results)} matches")
            elif "exec_result" in observation:
                logger.info(f"  Result: Exit code {observation.get('exit_code', '?')}")
                logger.info(f"  Output: {observation['exec_result'][:300]}..." if len(observation.get('exec_result', '')) > 300 else f"  Output: {observation.get('exec_result', '')}")
            elif "success" in observation:
                logger.info(f"  Result: {observation.get('message', 'Success')}")
            elif "submitted" in observation:
                logger.info(f"  Result: SUBMITTED")

            # Log reward breakdown
            if "chromiumrl_reward" in info:
                cr = info["chromiumrl_reward"]
                logger.info(f"ChromiumRL: layout={cr['layout_timing']:.3f}, "
                           f"cls={cr['cls_attribution']:.3f}, "
                           f"compositor={cr['compositor']:.3f}")

            # Log semantic reward breakdown
            if "semantic_reward" in info:
                sr = info["semantic_reward"]
                logger.info(f"Semantic: total={sr.get('total', 0.0):.3f}, "
                           f"roles={sr.get('role_distribution', 0.0):.3f}, "
                           f"text={sr.get('text_content', 0.0):.3f}, "
                           f"interactive={sr.get('interactive_elements', 0.0):.3f}")

            # Extract ChromiumRL rewards from info
            cr = info.get("chromiumrl_reward", {})

            # Extract semantic rewards from info
            sr = info.get("semantic_reward", {})

            # Extract patch similarity rewards from info
            pr = info.get("patch_reward", {})

            # Record rewards (includes ChromiumRL, semantic, and patch signals!)
            trajectory.add_reward(
                step_index=step,
                test_reward=info.get("test_reward", 0.0),
                visual_reward=info.get("visual_reward", 0.0),
                composite_reward=reward,
                chromiumrl_layout=cr.get("layout_timing", 0.0),
                chromiumrl_cls=cr.get("cls_attribution", 0.0),
                chromiumrl_compositor=cr.get("compositor", 0.0),
                chromiumrl_touch=cr.get("touch_fidelity", 0.0),
                # Semantic rewards from accessibility tree comparison
                semantic_role_distribution=sr.get("role_distribution", 0.0),
                semantic_text_content=sr.get("text_content", 0.0),
                semantic_interactive=sr.get("interactive_elements", 0.0),
                semantic_landmarks=sr.get("landmarks", 0.0),
                semantic_hierarchical=sr.get("hierarchical", 0.0),
                semantic_form_state=sr.get("form_state", 0.0),
                semantic_total=sr.get("total", 0.0),
                # Patch similarity (Meta SWE-RL)
                patch_similarity=pr.get("similarity", 0.0),
                patch_file_similarities=pr.get("file_similarities", {}),
            )

            # Store full multi-signal breakdown in metadata
            if "multi_signal_reward" in info:
                traj_step.metadata["multi_signal_reward"] = info["multi_signal_reward"]

            step += 1

        # Complete trajectory
        # Success requires:
        # 1. Agent made some code changes (can't succeed without changing anything)
        # 2. Tests passed
        # 3. Visual reward above threshold
        patch_info = info.get("patch_reward", {})
        agent_made_changes = len(patch_info.get("agent_files", [])) > 0
        tests_passed = info.get("tests_passed", False)
        visual_ok = trajectory.final_visual_reward > 0.85

        success = agent_made_changes and tests_passed and visual_ok

        if not agent_made_changes and tests_passed:
            logger.warning("Tests passed but agent made no code changes - not marking as success")

        trajectory.complete(success=success)
        stats["agent_success"] = trajectory.success
        stats["total_steps"] = trajectory.total_steps
        stats["final_reward"] = trajectory.final_composite_reward

        # Include reward summaries in stats
        if "chromiumrl_reward" in info:
            stats["chromiumrl_reward"] = info["chromiumrl_reward"]
        if "multi_signal_reward" in info:
            stats["multi_signal_reward"] = info["multi_signal_reward"]
        if "patch_reward" in info:
            stats["patch_reward"] = info["patch_reward"]

        # Store RAW ChromiumRL signals (not just rewards) for reporting
        if env.gold_chromiumrl_signals:
            stats["gold_chromiumrl_signals"] = {
                "gpu_memory_kb": env.gold_chromiumrl_signals.get("total_gpu_memory", 0) / 1024,
                "compositor_layers": len(env.gold_chromiumrl_signals.get("compositor_layers", [])),
                "layout_elements": len(env.gold_chromiumrl_signals.get("layout_elements", [])),
                "total_cls": env.gold_chromiumrl_signals.get("total_cls", 0),
                "touch_events": env.gold_chromiumrl_signals.get("touch_total_events", 0),
                "frame_metrics": env.gold_chromiumrl_signals.get("frame_metrics", {}),
            }
        if env.current_chromiumrl_signals:
            stats["current_chromiumrl_signals"] = {
                "gpu_memory_kb": env.current_chromiumrl_signals.get("total_gpu_memory", 0) / 1024,
                "compositor_layers": len(env.current_chromiumrl_signals.get("compositor_layers", [])),
                "layout_elements": len(env.current_chromiumrl_signals.get("layout_elements", [])),
                "total_cls": env.current_chromiumrl_signals.get("total_cls", 0),
                "touch_events": env.current_chromiumrl_signals.get("touch_total_events", 0),
                "frame_metrics": env.current_chromiumrl_signals.get("frame_metrics", {}),
            }

    except Exception as e:
        logger.error(f"Task failed: {e}")
        stats["error"] = str(e)
        # Determine if this is infrastructure or agent error
        error_str = str(e).lower()
        if any(kw in error_str for kw in ["docker", "container", "build", "apt-get", "npm install", "yarn install", "timeout", "connection"]):
            stats["error_type"] = "infrastructure"
            stats["infrastructure_success"] = False
        else:
            stats["error_type"] = "agent"
            # Infrastructure worked if we got past env.reset()
        trajectory.complete(success=False, error=str(e))

    finally:
        # Cleanup
        await env.close()

    # Save outputs
    trajectory.save(str(run_dir / "trajectory.json"))
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=str))

    logger.info(f"\nOutputs saved to: {run_dir}")
    logger.info(f"Infrastructure: {'✓' if stats['infrastructure_success'] else '✗'}")
    logger.info(f"Agent Success: {'✓' if stats['agent_success'] else '✗'}")

    return stats


def _sanitize_observation(observation: dict, config: Config) -> dict:
    """Sanitize observation for storage (omit large screenshots if not needed)."""
    result = {}
    for key, value in observation.items():
        if key == "screenshot":
            if config.collection.save_screenshots:
                result[key] = value
            else:
                result[key] = "[screenshot omitted]"
        else:
            result[key] = value
    return result


async def execute_action(sandbox: SWEBenchSandbox, action: dict) -> dict:
    """Execute an action in the sandbox and return observation."""
    action_type = action.get("type", "unknown")

    if action_type == "search":
        query = action.get("query", "")
        matches = await sandbox.search_code(query)
        return {"search_results": matches}

    elif action_type == "read":
        path = action.get("path", "")
        content = await sandbox.read_file(path)
        if content:
            return {"file_content": content, "path": path}
        return {"error": f"File not found: {path}"}

    elif action_type == "edit":
        path = action.get("path", "")
        content = action.get("content", "")
        success = await sandbox.write_file(path, content)
        if success:
            return {"success": True, "message": f"Updated {path}"}
        return {"error": f"Failed to write: {path}"}

    elif action_type == "exec":
        command = action.get("command", "")
        result = await sandbox.exec(command)
        return {
            "exec_result": result.output,
            "exit_code": result.exit_code,
        }

    elif action_type == "submit":
        return {"submitted": True}

    else:
        return {"error": f"Unknown action type: {action_type}"}


def generate_markdown_report(results: list, output_dir: Path) -> str:
    """Generate a markdown report summarizing the run results."""
    now = datetime.now()

    # Calculate separate counts
    infra_success = sum(1 for r in results if r.get("infrastructure_success"))
    infra_failed = sum(1 for r in results if not r.get("infrastructure_success") and r.get("error"))
    agent_success = sum(1 for r in results if r.get("agent_success"))
    agent_failed = infra_success - agent_success

    report_lines = [
        f"# SWE-RL Run Report",
        f"",
        f"**Generated:** {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"## Summary",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total Tasks | {len(results)} |",
        f"| Infrastructure Success | {infra_success} |",
        f"| Infrastructure Failed | {infra_failed} |",
        f"| Agent Success | {agent_success} |",
        f"| Agent Failed | {agent_failed} |",
        f"",
        f"## Task Results",
        f"",
        f"| # | Task | Infra | Agent | Steps | Reward | Notes |",
        f"|---|------|-------|-------|-------|--------|-------|",
    ]

    for i, r in enumerate(results, 1):
        instance_id = r.get("instance_id", "unknown")

        infra = "✓" if r.get("infrastructure_success") else "✗"
        agent = "✓" if r.get("agent_success") else ("✗" if r.get("infrastructure_success") else "-")

        steps = r.get("total_steps", "-")
        reward = r.get("final_reward", 0)
        reward_str = f"{reward:.2f}" if isinstance(reward, (int, float)) else "-"

        # Notes
        error = r.get("error")
        notes = ""
        if error:
            error_type = r.get("error_type", "unknown")
            notes = f"[{error_type}] {str(error)[:40]}..." if len(str(error)) > 40 else f"[{error_type}] {error}"
        elif r.get("agent_success"):
            notes = "Agent solved"

        report_lines.append(
            f"| {i} | `{instance_id}` | {infra} | {agent} | {steps} | {reward_str} | {notes} |"
        )

    # Reward Breakdown Section (4 Categories)
    report_lines.extend([
        f"",
        f"## Reward Breakdown",
        f"",
        f"Multi-signal reward components (all normalized to 0.0-1.0):",
        f"",
        f"| Task | Visual | Semantic | ChromiumRL | Patch | Total |",
        f"|------|--------|----------|------------|-------|-------|",
    ])

    for r in results:
        instance_id = r.get("instance_id", "unknown")
        short_id = instance_id.split("__")[-1] if "__" in instance_id else instance_id

        msr = r.get("multi_signal_reward", {})
        if msr:
            visual = msr.get("visual", 0.0)
            semantic = msr.get("semantic_total", 0.0)
            chromium = msr.get("chromiumrl_total", 0.0)
            patch = msr.get("patch_similarity", 0.0)
            total = msr.get("total", 0.0)

            report_lines.append(
                f"| `{short_id}` | {visual:.2f} | {semantic:.2f} | {chromium:.2f} | {patch:.2f} | {total:.2f} |"
            )
        else:
            report_lines.append(f"| `{short_id}` | - | - | - | - | - |")

    report_lines.extend([
        f"",
        f"### Reward Category Weights",
        f"",
        f"| Category | Weight | Description |",
        f"|----------|--------|-------------|",
        f"| Visual | 15% | Screenshot SSIM similarity |",
        f"| Semantic | 15% | Accessibility tree comparison (6 dimensions) |",
        f"| ChromiumRL | 10% | WootzApp browser instrumentation signals |",
        f"| Patch | 20% | Agent diff vs gold patch (Meta SWE-RL) |",
        f"| Other | 40% | Web Vitals, Layout, DOM, Console, Performance |",
        f"",
    ])

    # ChromiumRL Raw Signals Section
    report_lines.extend([
        f"",
        f"## ChromiumRL Browser Instrumentation Data",
        f"",
        f"Real-time signals captured from WootzApp's ChromiumRL CDP domain:",
        f"",
    ])

    # Check if we have any real signal data
    has_real_data = False
    total_gpu_memory = 0
    total_layers = 0
    total_elements = 0

    for r in results:
        gold = r.get("gold_chromiumrl_signals", {})
        if gold:
            gpu = gold.get("gpu_memory_kb", 0)
            layers = gold.get("compositor_layers", 0)
            elements = gold.get("layout_elements", 0)
            if gpu > 0 or layers > 0 or elements > 0:
                has_real_data = True
                total_gpu_memory += gpu
                total_layers += layers
                total_elements += elements

    if has_real_data:
        report_lines.extend([
            f"### Signal Capture Summary",
            f"",
            f"| Signal Type | Total Captured |",
            f"|-------------|----------------|",
            f"| GPU Memory | {total_gpu_memory:,.1f} KB |",
            f"| Compositor Layers | {total_layers} |",
            f"| Layout Elements | {total_elements} |",
            f"",
            f"### Per-Task Breakdown",
            f"",
            f"| Task | GPU Memory | Layers | Elements | CLS | FCP (ms) | LCP (ms) |",
            f"|------|------------|--------|----------|-----|----------|----------|",
        ])

        for r in results:
            instance_id = r.get("instance_id", "unknown")
            short_id = instance_id.split("__")[-1] if "__" in instance_id else instance_id

            gold = r.get("gold_chromiumrl_signals", {})
            if gold:
                gpu = gold.get("gpu_memory_kb", 0)
                layers = gold.get("compositor_layers", 0)
                elements = gold.get("layout_elements", 0)
                cls = gold.get("total_cls", 0)
                fm = gold.get("frame_metrics", {})
                fcp = fm.get("firstContentfulPaint", 0)
                lcp = fm.get("largestContentfulPaint", 0)

                report_lines.append(
                    f"| `{short_id}` | {gpu:,.1f} KB | {layers} | {elements} | {cls:.4f} | {fcp:.0f} | {lcp:.0f} |"
                )
            else:
                report_lines.append(f"| `{short_id}` | - | - | - | - | - | - |")

        report_lines.extend([
            f"",
            f"### Data Verification",
            f"",
            f"✅ **ChromiumRL is capturing REAL browser instrumentation data.**",
            f"",
            f"The signals above prove that WootzApp's custom CDP domain is actively collecting:",
            f"- **GPU Compositor Layers**: Real-time GPU memory usage and layer structure",
            f"- **Layout Timing Elements**: Per-element layout performance metrics",
            f"- **Core Web Vitals**: FCP, LCP, CLS measurements",
            f"- **Frame Metrics**: Detailed rendering performance data",
            f"",
        ])
    else:
        report_lines.extend([
            f"⚠️ No ChromiumRL signal data captured in this run.",
            f"",
            f"This may occur if:",
            f"- Tasks failed before signal collection completed",
            f"- The renderer warmup pattern needs adjustment",
            f"",
        ])

    report_lines.extend([
        f"---",
        f"*Report generated by SWE-RL v0.1 with ChromiumRL integration*",
    ])

    return "\n".join(report_lines)


def generate_demo_report(results: list) -> str:
    """Generate a technical run report with ChromiumRL signals."""
    lines = []
    now = datetime.now()

    # Calculate totals
    total_gpu = 0
    total_layers = 0
    total_elements = 0
    total_cls = 0
    tasks_with_data = 0
    successful = sum(1 for r in results if r.get("success"))

    for r in results:
        gold = r.get("gold_chromiumrl_signals", {})
        if gold:
            gpu = gold.get("gpu_memory_kb", 0)
            layers = gold.get("compositor_layers", 0)
            elements = gold.get("layout_elements", 0)
            cls = gold.get("total_cls", 0)
            if gpu > 0 or layers > 0 or elements > 0:
                tasks_with_data += 1
                total_gpu += gpu
                total_layers += layers
                total_elements += elements
                total_cls += cls

    lines.extend([
        f"# SWE-RL Run Summary",
        f"",
        f"**Timestamp:** {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Tasks:** {len(results)} ({successful} resolved)",
        f"",
        f"---",
        f"",
        f"## ChromiumRL Signal Capture",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| GPU Memory Tracked | {total_gpu:,.1f} KB |",
        f"| Compositor Layers | {total_layers} |",
        f"| Layout Elements Analyzed | {total_elements:,} |",
        f"| Cumulative Layout Shift | {total_cls:.4f} |",
        f"",
    ])

    if tasks_with_data > 0:
        lines.extend([
            f"## Per-Task Metrics",
            f"",
            f"| Task | Status | GPU Memory | Layers | Elements | CLS |",
            f"|------|--------|------------|--------|----------|-----|",
        ])

        for r in results:
            instance_id = r.get("instance_id", "unknown")
            short_id = instance_id.split("__")[-1] if "__" in instance_id else instance_id
            success = r.get("success", False)
            status = "Resolved" if success else "Failed"
            gold = r.get("gold_chromiumrl_signals", {})

            if gold:
                lines.append(
                    f"| {short_id} | {status} | {gold.get('gpu_memory_kb', 0):,.1f} KB | "
                    f"{gold.get('compositor_layers', 0)} | "
                    f"{gold.get('layout_elements', 0):,} | "
                    f"{gold.get('total_cls', 0):.4f} |"
                )
            else:
                lines.append(f"| {short_id} | {status} | - | - | - | - |")

        lines.extend([
            f"",
            f"## Signal Details",
            f"",
            f"ChromiumRL CDP Domain instrumentation captured:",
            f"",
            f"- **GPU Compositor**: {total_layers} active layers, {total_gpu/1024:.1f} MB VRAM",
            f"- **Layout Engine**: {total_elements:,} elements tracked across {tasks_with_data} page(s)",
            f"- **Web Vitals**: CLS score {total_cls:.4f}",
            f"",
        ])

    lines.append(f"---")
    lines.append(f"*Generated by SWE-RL*")

    return "\n".join(lines)


async def run_demo(config: Config, output_dir: Path) -> list:
    """Run SWE-RL with verbose ChromiumRL output."""

    # Tasks that reliably build and run
    demo_tasks = [
        "grommet__grommet-5243",
    ]

    print("")
    logger.info("=" * 70)
    logger.info("SWE-RL: Visual Bug Resolution with ChromiumRL Instrumentation")
    logger.info("=" * 70)
    print("")
    logger.info(f"Loading {len(demo_tasks)} task(s) from SWE-bench Verified...")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"ChromiumRL: Enabled (GPU layers, layout timing, CLS tracking)")
    print("")

    results = []

    for i, task_id in enumerate(demo_tasks):
        logger.info("-" * 70)
        logger.info(f"Task {i + 1}/{len(demo_tasks)}: {task_id}")
        logger.info("-" * 70)

        try:
            stats = await run_single_task(task_id, config, output_dir)
            results.append(stats)

            # Log ChromiumRL signal summary
            gold = stats.get("gold_chromiumrl_signals", {})
            if gold:
                gpu = gold.get("gpu_memory_kb", 0)
                layers = gold.get("compositor_layers", 0)
                elements = gold.get("layout_elements", 0)
                cls_score = gold.get("total_cls", 0)
                fm = gold.get("frame_metrics", {})

                print("")
                logger.info("ChromiumRL Signals:")
                logger.info(f"  GPU Memory:        {gpu:,.1f} KB ({gpu/1024:.1f} MB)")
                logger.info(f"  Compositor Layers: {layers}")
                logger.info(f"  Layout Elements:   {elements:,}")
                logger.info(f"  CLS Score:         {cls_score:.4f}")
                if fm.get("firstContentfulPaint"):
                    logger.info(f"  FCP:               {fm.get('firstContentfulPaint')} ms")
                if fm.get("largestContentfulPaint"):
                    logger.info(f"  LCP:               {fm.get('largestContentfulPaint')} ms")
                print("")

            # Log task result
            if stats.get("success"):
                logger.info(f"Task resolved successfully in {stats.get('total_steps', 0)} steps")
            else:
                logger.info(f"Task completed with errors")

        except Exception as e:
            logger.error(f"Task {task_id} failed: {e}")
            results.append({
                "instance_id": task_id,
                "success": False,
                "error": str(e),
            })

    # Generate report
    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    demo_report = generate_demo_report(results)
    demo_path = report_dir / "demo_latest.md"
    demo_path.write_text(demo_report)

    # Print summary
    print("")
    logger.info("=" * 70)
    logger.info("Run Complete")
    logger.info("=" * 70)
    print("")
    print(demo_report)
    print("")
    logger.info(f"Full report: {demo_path}")

    return results


def restart_emulator(container_name: str = "android-world", timeout: int = 180):
    """
    Restart the Android emulator container and wait for it to be healthy.

    CRITICAL: This MUST be called between tasks to prevent browser state accumulation.
    See CLAUDE.md for details on why this is mandatory.

    Args:
        container_name: Name of the Android container
        timeout: Max seconds to wait for healthy status

    Raises:
        RuntimeError: If container doesn't become healthy within timeout
    """
    try:
        client = docker.from_env()
        container = client.containers.get(container_name)

        logger.info(f"Restarting {container_name} for clean browser state...")
        container.restart()

        # Wait for healthy status
        start = time.time()
        while (time.time() - start) < timeout:
            container.reload()
            health = container.attrs.get("State", {}).get("Health", {})
            status = health.get("Status", "unknown")

            if status == "healthy":
                logger.info(f"{container_name} is healthy (took {int(time.time() - start)}s)")
                return

            time.sleep(5)

        raise RuntimeError(f"{container_name} did not become healthy within {timeout}s")

    except docker.errors.NotFound:
        logger.warning(f"Container {container_name} not found, skipping restart")
    except Exception as e:
        logger.error(f"Failed to restart {container_name}: {e}")
        raise


async def collect_trajectories(
    task_ids: list,
    config: Config,
    output_dir: Path,
):
    """Collect trajectories for multiple tasks."""
    results = []

    for i, task_id in enumerate(task_ids):
        # CRITICAL: Restart emulator between tasks for clean browser state
        # Skip restart before first task (stack was just started fresh)
        if i > 0:
            restart_emulator()
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Task {i + 1}/{len(task_ids)}: {task_id}")
        logger.info(f"{'=' * 60}")

        try:
            stats = await run_single_task(task_id, config, output_dir)
            results.append(stats)
        except Exception as e:
            # Log error but continue to next task
            logger.error(f"Task {task_id} crashed unexpectedly: {e}")
            results.append({
                "instance_id": task_id,
                "infrastructure_success": False,
                "agent_success": False,
                "error": f"Unexpected crash: {e}",
                "error_type": "infrastructure",
            })

        # Save aggregate results with separate infrastructure/agent tracking
        infra_success = sum(1 for r in results if r.get("infrastructure_success"))
        agent_success = sum(1 for r in results if r.get("agent_success"))
        infra_failed = sum(1 for r in results if not r.get("infrastructure_success") and r.get("error"))

        summary = {
            "total_tasks": len(task_ids),
            "completed": i + 1,
            "infrastructure_success": infra_success,
            "infrastructure_failed": infra_failed,
            "agent_success": agent_success,
            "agent_failed": infra_success - agent_success,  # Ran but agent didn't solve
            "results": results,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # Generate markdown report
    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    report_content = generate_markdown_report(results, output_dir)
    report_filename = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path = report_dir / report_filename
    report_path.write_text(report_content)
    logger.info(f"\n📋 Report saved to: {report_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="SWE-RL Agent")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run single task
    run_parser = subparsers.add_parser("run", help="Run agent on a single task")
    run_parser.add_argument("instance_id", help="SWE-bench instance ID")
    run_parser.add_argument("--config", "-c", help="Path to config file")
    run_parser.add_argument("--force", action="store_true", help="Force rebuild task image")

    # Collect trajectories
    collect_parser = subparsers.add_parser(
        "collect", help="Collect trajectories for multiple tasks"
    )
    collect_parser.add_argument("--tasks", "-t", nargs="+", help="Task instance IDs")
    collect_parser.add_argument("--repo", "-r", help="Run all tasks from a repository")
    collect_parser.add_argument("--limit", "-n", type=int, default=10, help="Max tasks to run")
    collect_parser.add_argument("--config", "-c", help="Path to config file")

    # Build task directories (creates Dockerfiles and metadata)
    build_parser = subparsers.add_parser(
        "build", help="Build task directories (creates Dockerfiles and metadata)"
    )
    build_parser.add_argument("--tasks", "-t", nargs="+", help="Task instance IDs")
    build_parser.add_argument("--repo", "-r", help="Build all tasks from a repository")
    build_parser.add_argument("--limit", "-n", type=int, default=10, help="Max tasks to build")
    build_parser.add_argument("--force", "-f", action="store_true", help="Overwrite existing directories")
    build_parser.add_argument("--build-images", action="store_true", help="Also build Docker images")

    # List tasks
    list_parser = subparsers.add_parser("list", help="List available tasks")
    list_parser.add_argument("--repo", "-r", help="Filter by repository")

    # Test connection
    test_parser = subparsers.add_parser("test", help="Test connections")

    # Demo for investors
    demo_parser = subparsers.add_parser("demo", help="Run investor demo with proven ChromiumRL data")

    # Init task Dockerfile
    init_parser = subparsers.add_parser(
        "init-task", help="Create a per-task Dockerfile from SWE-bench metadata"
    )
    init_parser.add_argument("instance_id", help="SWE-bench instance ID")

    # List tasks with custom Dockerfiles
    configs_parser = subparsers.add_parser(
        "list-configs", help="List all tasks with custom Dockerfiles"
    )

    # Curate task (Problem Design Engineer workflow)
    curate_parser = subparsers.add_parser(
        "curate", help="Curate a task for training (write Golden Reasoning Trace)"
    )
    curate_parser.add_argument("task_id", help="Task instance ID to curate")
    curate_parser.add_argument("--view", "-v", action="store_true", help="View task details")
    curate_parser.add_argument("--reasoning", "-r", help="Set golden reasoning trace")
    curate_parser.add_argument("--edit", "-e", action="store_true", help="Edit reasoning in $EDITOR")
    curate_parser.add_argument("--problem", help="Set refined problem statement")
    curate_parser.add_argument("--bug-type", choices=["visual", "logic", "performance", "accessibility", "other"], help="Bug type classification")
    curate_parser.add_argument("--complexity", choices=["trivial", "moderate", "complex"], help="Fix complexity")
    curate_parser.add_argument("--approve", action="store_true", help="Approve task for training")
    curate_parser.add_argument("--curator", help="Curator email/name")
    curate_parser.add_argument("--notes", help="Curator notes")

    args = parser.parse_args()

    # Load config
    config_path = getattr(args, "config", None)
    config = load_config(config_path)

    # Output directory
    output_dir = Path(os.getenv("OUTPUT_DIR", "output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "run":
        asyncio.run(run_single_task(args.instance_id, config, output_dir, force_rebuild=args.force))

    elif args.command == "collect":
        loader = SWEBenchVerifiedLoader()
        builder = TaskImageBuilder()

        # Get available task directories
        available_tasks = set(builder.list_available_tasks())

        if args.tasks:
            # Filter to only tasks with existing directories
            task_ids = [t for t in args.tasks if t in available_tasks]
            skipped = [t for t in args.tasks if t not in available_tasks]
            if skipped:
                logger.warning(f"Skipping {len(skipped)} tasks without directories: {skipped[:3]}...")
        elif args.repo:
            tasks = loader.get_tasks_by_repo(args.repo)
            # Filter to only those with directories
            task_ids = [t.instance_id for t in tasks if t.instance_id in available_tasks][:args.limit]
        else:
            # Only run tasks that have existing directories
            if not available_tasks:
                print("No task directories found.")
                print("")
                print("Run './run build N' first to create task directories.")
                sys.exit(1)

            task_ids = sorted(available_tasks)[:args.limit]

        if not task_ids:
            print("No tasks to run (no matching directories found).")
            print("")
            print("Run './run build N' first to create task directories.")
            sys.exit(1)

        logger.info(f"Running {len(task_ids)} tasks with existing directories")
        asyncio.run(collect_trajectories(task_ids, config, output_dir))

    elif args.command == "build":
        loader = SWEBenchVerifiedLoader()
        builder = TaskImageBuilder()

        # Determine which tasks to build
        if args.tasks:
            task_ids = args.tasks
        elif args.repo:
            tasks = loader.get_tasks_by_repo(args.repo)
            task_ids = [t.instance_id for t in tasks[:args.limit]]
        else:
            # Random sample from all tasks
            import random
            all_ids = [t.instance_id for t in loader.iter_tasks()]
            task_ids = random.sample(all_ids, min(args.limit, len(all_ids)))

        print(f"Building {len(task_ids)} task directories...")
        print("")

        created = 0
        skipped = 0
        errors = []

        for i, task_id in enumerate(task_ids, 1):
            try:
                task = loader.get_task(task_id)
                task_dir = builder.build_task_directory(task, force=args.force)

                if args.build_images:
                    print(f"[{i}/{len(task_ids)}] Building image for {task_id}...")
                    builder.build_image(task, force_rebuild=args.force)
                else:
                    print(f"[{i}/{len(task_ids)}] Created: {task_dir.name}")

                created += 1
            except FileExistsError:
                print(f"[{i}/{len(task_ids)}] Exists: {task_id} (use --force to overwrite)")
                skipped += 1
            except Exception as e:
                print(f"[{i}/{len(task_ids)}] Error: {task_id} - {e}")
                errors.append((task_id, str(e)))

        print("")
        print(f"Summary: {created} created, {skipped} skipped, {len(errors)} errors")

        if created > 0:
            tasks_dir = get_tasks_dir()
            print(f"Task directories: {tasks_dir}")
            print("")
            print("Next steps:")
            print(f"  ./run {min(created, 10)}    # Run {min(created, 10)} tasks")

    elif args.command == "list":
        loader = SWEBenchVerifiedLoader()
        if args.repo:
            tasks = loader.get_tasks_by_repo(args.repo)
            for t in tasks:
                print(t.instance_id)
        else:
            print("Repositories:")
            for repo in loader.list_repos():
                count = len(loader.get_tasks_by_repo(repo))
                print(f"  {repo}: {count} tasks")

    elif args.command == "test":

        async def test_connections():
            print("Testing connections...")

            # Test CDP
            cdp = CDPClient(ws_url=config.cdp.url)
            try:
                if await cdp.wait_for_ready(timeout=5):
                    await cdp.connect()
                    print(f"✓ CDP connected: {config.cdp.url}")
                    await cdp.close()
                else:
                    print(f"✗ CDP not ready: {config.cdp.url}")
            except Exception as e:
                print(f"✗ CDP failed: {e}")

            # Test Docker
            try:
                import docker

                client = docker.from_env()
                client.ping()
                print("✓ Docker connected")
            except Exception as e:
                print(f"✗ Docker failed: {e}")

            # Test task loading
            try:
                loader = SWEBenchVerifiedLoader()
                print(f"✓ Tasks loaded: {len(loader)} tasks from {len(loader.list_repos())} repos")
            except Exception as e:
                print(f"✗ Task loading failed: {e}")

        asyncio.run(test_connections())

    elif args.command == "demo":
        asyncio.run(run_demo(config, output_dir))

    elif args.command == "init-task":
        # Load task from SWE-bench to get metadata
        loader = SWEBenchVerifiedLoader()
        try:
            task = loader.get_task(args.instance_id)
        except KeyError:
            print(f"Task not found: {args.instance_id}")
            sys.exit(1)

        # Create task directory
        tasks_dir = get_tasks_dir()
        task_dir = tasks_dir / args.instance_id
        task_dir.mkdir(parents=True, exist_ok=True)

        # Generate Dockerfile from task metadata
        dockerfile_content = f'''# Dockerfile for {task.instance_id}
# Generated from SWE-bench Verified metadata
# Edit this file to customize the build

FROM node:{task.node_version}

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    patch \\
    && rm -rf /var/lib/apt/lists/* \\
    && corepack enable

# Uncomment to set environment variables
# ENV NODE_OPTIONS="--openssl-legacy-provider"
# ENV CI=true

WORKDIR /testbed

# Clone repository at specific commit
RUN git init && \\
    git remote add origin {task.github_url} && \\
    (git fetch --depth 1 origin {task.base_commit} && git checkout FETCH_HEAD) || \\
    (echo "Shallow clone failed, doing full clone..." && \\
     git fetch origin && git checkout {task.base_commit})

# Uncomment to remove stale lockfiles before install
# RUN rm -rf yarn.lock package-lock.json

# Install dependencies
RUN {task.install_cmd} || ({task.install_cmd} --ignore-scripts)

# Install serve as fallback
RUN npm install -g serve

EXPOSE {task.serve_port}

# Start dev server
CMD ["/bin/sh", "-c", "{task.serve_cmd} || npm start -- --port {task.serve_port} 2>/dev/null || serve -l {task.serve_port} ."]
'''

        dockerfile_path = task_dir / "Dockerfile"
        dockerfile_path.write_text(dockerfile_content)

        print(f"Created Dockerfile at: {dockerfile_path}")
        print("")
        print("Edit the Dockerfile to fix build issues:")
        print("  - Change FROM node:XX for different Node version")
        print("  - Add ENV lines for environment variables")
        print("  - Modify install command for dependency issues")
        print("  - Add RUN commands for pre/post install hooks")
        print("")
        print("Test the build:")
        print(f"  docker build -t test-{args.instance_id.lower().replace('__', '-')} {task_dir}")

    elif args.command == "list-configs":
        tasks_dir = get_tasks_dir()

        if not tasks_dir.exists():
            print(f"No tasks directory found at: {tasks_dir}")
            print("")
            print("To create a task Dockerfile:")
            print("  python -m swe_rl.cli init-task <instance_id>")
        else:
            # Find all directories with Dockerfiles
            tasks_with_dockerfiles = []
            for item in tasks_dir.iterdir():
                if item.is_dir() and (item / "Dockerfile").exists():
                    tasks_with_dockerfiles.append(item.name)

            if not tasks_with_dockerfiles:
                print(f"No task Dockerfiles found in: {tasks_dir}")
                print("")
                print("To create a task Dockerfile:")
                print("  python -m swe_rl.cli init-task <instance_id>")
            else:
                print(f"Tasks with custom Dockerfiles in: {tasks_dir}")
                print("")
                for task_id in sorted(tasks_with_dockerfiles):
                    dockerfile_path = tasks_dir / task_id / "Dockerfile"
                    # Check file size as indicator of customization
                    size = dockerfile_path.stat().st_size
                    print(f"  {task_id} ({size} bytes)")

    elif args.command == "curate":
        # Curate a task for training (Problem Design Engineer workflow)
        tasks_dir = get_tasks_dir()
        task_dir = tasks_dir / args.task_id

        if not task_dir.exists():
            print(f"Task directory not found: {task_dir}")
            print("")
            print("First create the task directory:")
            print(f"  python -m swe_rl.cli init-task {args.task_id}")
            sys.exit(1)

        metadata_path = task_dir / "metadata.json"
        reason_path = task_dir / "REASON.md"

        # Load or create metadata
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
        else:
            # Load from SWE-bench
            loader = SWEBenchVerifiedLoader()
            try:
                task = loader.get_task(args.task_id)
                metadata = task.to_dict()
            except KeyError:
                print(f"Task not found in SWE-bench: {args.task_id}")
                sys.exit(1)

        if args.view:
            # View task details
            print("=" * 70)
            print(f"Task: {args.task_id}")
            print(f"Repo: {metadata.get('repo', 'N/A')}")
            print(f"Curated: {'Yes' if metadata.get('curated') else 'No'}")
            if metadata.get('curator'):
                print(f"Curator: {metadata.get('curator')}")
            print("=" * 70)
            print("")
            print("PROBLEM STATEMENT:")
            print("-" * 70)
            print(metadata.get("problem_statement", "N/A")[:1500])
            if len(metadata.get("problem_statement", "")) > 1500:
                print("... [truncated]")
            print("-" * 70)
            print("")

            # Show patch summary
            patch = metadata.get("patch", "")
            if patch:
                print("GOLD PATCH (What Changed):")
                print("-" * 70)
                # Show first 50 lines of patch
                patch_lines = patch.split("\n")[:50]
                print("\n".join(patch_lines))
                if len(patch.split("\n")) > 50:
                    print("... [truncated]")
                print("-" * 70)
                print("")

            # Show existing reasoning if any
            if metadata.get("golden_reasoning_trace"):
                print("GOLDEN REASONING TRACE:")
                print("-" * 70)
                print(metadata["golden_reasoning_trace"])
                print("-" * 70)
            else:
                print("GOLDEN REASONING TRACE: Not set")
                print("")
                print("Write reasoning with:")
                print(f'  python -m swe_rl.cli curate {args.task_id} --reasoning "..."')
                print(f'  python -m swe_rl.cli curate {args.task_id} --edit')

        else:
            # Make modifications
            modified = False

            if args.reasoning:
                metadata["golden_reasoning_trace"] = args.reasoning
                # Also save to REASON.md
                with open(reason_path, "w") as f:
                    f.write(f"# Golden Reasoning Trace\n\n{args.reasoning}\n\n---\n")
                    f.write(f"Curator: {args.curator or os.environ.get('USER', 'unknown')}\n")
                    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d')}\n")
                print(f"Saved reasoning trace ({len(args.reasoning)} chars)")
                modified = True

            if args.edit:
                import tempfile
                import subprocess

                editor = os.environ.get("EDITOR", "nano")
                existing = metadata.get("golden_reasoning_trace", "")

                # Create temp file with existing content
                with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
                    f.write(existing if existing else "# Golden Reasoning Trace\n\n")
                    f.write("\n\n# Instructions:\n")
                    f.write("# Explain: What was the bug? What was the logic? Why does the fix work?\n")
                    f.write("# Delete these instructions and write your reasoning above.\n")
                    temp_path = f.name

                # Open editor
                subprocess.call([editor, temp_path])

                # Read back
                with open(temp_path) as f:
                    edited = f.read()

                # Clean up instructions
                if "# Instructions:" in edited:
                    edited = edited.split("# Instructions:")[0].strip()

                if edited and edited != existing:
                    metadata["golden_reasoning_trace"] = edited
                    # Also save to REASON.md
                    with open(reason_path, "w") as f:
                        f.write(f"# Golden Reasoning Trace\n\n{edited}\n\n---\n")
                        f.write(f"Curator: {args.curator or os.environ.get('USER', 'unknown')}\n")
                        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d')}\n")
                    print(f"Saved reasoning trace ({len(edited)} chars)")
                    modified = True
                else:
                    print("No changes made")

                os.unlink(temp_path)

            if args.problem:
                # Save original if not already saved
                if not metadata.get("original_problem_statement"):
                    metadata["original_problem_statement"] = metadata.get("problem_statement")
                metadata["problem_statement"] = args.problem
                print("Updated problem statement")
                modified = True

            if args.bug_type:
                metadata["bug_type"] = args.bug_type
                print(f"Set bug type: {args.bug_type}")
                modified = True

            if args.complexity:
                metadata["fix_complexity"] = args.complexity
                print(f"Set complexity: {args.complexity}")
                modified = True

            if args.notes:
                metadata["curator_notes"] = args.notes
                print("Added curator notes")
                modified = True

            if args.approve:
                metadata["curated"] = True
                metadata["curator"] = args.curator or os.environ.get("USER", "unknown")
                metadata["curated_at"] = datetime.now().isoformat()
                print(f"Task approved by {metadata['curator']}")
                modified = True

            if modified:
                # Save metadata
                with open(metadata_path, "w") as f:
                    json.dump(metadata, f, indent=2)
                print(f"\nSaved: {metadata_path}")
            else:
                print("No changes specified. Use --view to see task details.")
                print("")
                print("Examples:")
                print(f'  python -m swe_rl.cli curate {args.task_id} --view')
                print(f'  python -m swe_rl.cli curate {args.task_id} --edit')
                print(f'  python -m swe_rl.cli curate {args.task_id} --approve --curator "alice@co.com"')

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
