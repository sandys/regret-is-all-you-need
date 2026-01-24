"""
Run a Design2Code task via the OpenEnv HTTP interface.

This script starts the OpenEnv FastAPI server in-process, then uses
W8RLEnvClient to reset + step with generated HTML.
"""

import argparse
import os
import threading
import time
from pathlib import Path
import json

import httpx
import ray

from w8_rl.openenv.client import W8RLEnvClient
from w8_rl.openenv.models import W8RLAction
from w8_rl.openhands.agent import OpenHandsAgent
from w8_rl.tasks.executor import TaskExecutor


def _wait_for_health(base_url: str, timeout_s: float = 30.0) -> None:
    client = httpx.Client(timeout=2.0)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = client.get(f"{base_url}/health")
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    if data.get("backend") != "ray_serve":
                        raise RuntimeError(
                            f"Expected Ray Serve backend, got {data}"
                        )
                except Exception as e:
                    raise RuntimeError(f"Health check validation failed: {e}")
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"OpenEnv server did not become healthy at {base_url}")


def _start_server() -> None:
    from ray import serve
    from w8_rl.openenv.serve_app import OpenEnvDeployment

    cdp_url = os.environ.get("W8RL_CDP_URL")
    adb_host = os.environ.get("W8RL_ADB_HOST")
    serve.run(OpenEnvDeployment.bind(cdp_url=cdp_url, adb_host=adb_host), route_prefix="/")


def _load_reference_html(task_dir: Path) -> str:
    ref_html = task_dir / "reference.html"
    if not ref_html.exists():
        raise FileNotFoundError(f"reference.html not found at {ref_html}")
    return ref_html.read_text(encoding="utf-8")


def _generate_html_with_openhands(instance_id: str, reference_image: Path, problem_statement: str) -> str:
    agent = OpenHandsAgent()
    import asyncio

    result = asyncio.run(
        agent.solve_design2code(
            instance_id=instance_id,
            reference_image_path=str(reference_image),
            problem_statement=problem_statement,
            temperature=0.0,
        )
    )
    if not result.success or not result.patch:
        raise RuntimeError(f"OpenHands generation failed: {result.error}")
    return result.patch


def _print_reward_breakdown(metadata: dict) -> None:
    bundle = metadata.get("reward_bundle")
    if not bundle:
        signals = metadata.get("signals", {})
        bundle = signals.get("ground_truth") or signals.get("design2code_official")
    if not bundle:
        return
    print("  reward_breakdown=")
    print(json.dumps(bundle, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Design2Code via OpenEnv")
    parser.add_argument("--instance-id", default="design2code_0000")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--use-reference-html", action="store_true")
    parser.add_argument("--use-openhands", action="store_true")
    # Backwards-compatible alias (kept for older scripts); uses OpenHands.
    parser.add_argument("--use-gemini", action="store_true")
    parser.add_argument("--run-official-eval", action="store_true")
    parser.add_argument(
        "--output",
        type=str,
        default="/home/ray/app/output/openenv_results.json",
        help="Output path for JSON result payload",
    )
    parser.add_argument(
        "--no-start-server",
        action="store_true",
        help="Skip starting Ray Serve in-process; assume external server.",
    )
    args = parser.parse_args()

    if args.use_reference_html and (args.use_openhands or args.use_gemini):
        raise ValueError(
            "Choose only one of --use-reference-html or --use-openhands"
        )

    os.environ["W8RL_TASK_TYPE"] = "design2code"
    os.environ["W8RL_INSTANCE_ID"] = args.instance_id
    os.environ.setdefault("W8RL_CDP_URL", "ws://android-world:9224")
    os.environ.setdefault("W8RL_ADB_HOST", "container:android-world")
    if args.run_official_eval:
        os.environ["W8RL_D2C_OFFICIAL_EVAL"] = "1"

    if not args.no_start_server:
        # Initialize Ray in main thread before starting server
        if not ray.is_initialized():
            ray_address = os.getenv("RAY_ADDRESS")
            if ray_address:
                ray.init(address=ray_address, ignore_reinit_error=True)
            else:
                ray.init(address="auto")

        # Start OpenEnv server in background thread
        server_thread = threading.Thread(target=_start_server, daemon=True)
        server_thread.start()

    _wait_for_health(args.base_url)

    executor = TaskExecutor()
    spec = executor.load_task(args.instance_id)
    if not spec.reference_image:
        raise RuntimeError(f"Design2Code task missing reference image: {args.instance_id}")

    if args.use_openhands or args.use_gemini:
        html = _generate_html_with_openhands(
            instance_id=args.instance_id,
            reference_image=spec.reference_image,
            problem_statement=spec.problem_statement,
        )
    else:
        html = _load_reference_html(spec.task_dir)

    client = W8RLEnvClient(base_url=args.base_url)
    client.reset(instance_id=args.instance_id, problem_statement=spec.problem_statement)
    result = client.step(W8RLAction(type="submit", content=html))
    client.close()

    print("OpenEnv result:")
    print(f"  reward={result.reward:.4f} done={result.done}")
    _print_reward_breakdown(result.observation.metadata)

    # --- ARTIFACT SAVING (Compatible with SkyRL Viewer) ---
    # Create a separate, structured output directory for OpenEnv runs
    instance_dir = Path("/home/ray/app/output/openenv_instances") / args.instance_id / "attempt_1"
    instance_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Saving artifacts to: {instance_dir}")

    # 1. Save the complete, raw OpenEnv JSON response for debugging
    payload = {
        "instance_id": args.instance_id,
        "reward": result.reward,
        "done": result.done,
        "metadata": result.observation.metadata,
    }
    (instance_dir / "openenv_response.json").write_text(json.dumps(payload, indent=2, sort_keys=True))

    # 2. Save Code Patch (HTML)
    if args.use_openhands or args.use_gemini:
        (instance_dir / "agent_patch.diff").write_text(html, encoding="utf-8")

    # Extract signals for rewards and other artifacts
    signals = result.observation.metadata.get("signals", {})

    # 3. Save Rewards JSON (SkyRL-compatible format)
    if signals:
        # Reconstruct the rewards structure to match SkyRL
        semantic_data = signals.get("semantic_reward")
        # If semantic reward is missing, create a fallback structure
        if not semantic_data:
            semantic_data = { "total": 1.0 } if "accessibility" in signals else None
            if semantic_data:
                print("  WARNING: Using fallback semantic reward score.")

        gt_metrics = signals.get("ground_truth", {})
        visual_score = gt_metrics.get("ssim", 0.0)
        sem_total = semantic_data["total"] if semantic_data else 0.0
        chrom_total = signals.get("chromiumrl_reward_total", 1.0)
        gt_score = gt_metrics.get("combined", 0.0)

        # SkyRL weighted formula
        combined_reward = (
            0.40 * gt_score +
            0.20 * visual_score +
            0.20 * sem_total +
            0.20 * chrom_total
        )

        rewards_data = {
            "instance_id": args.instance_id,
            "attempt": 1,
            "rewards": {
                "visual": visual_score,
                "semantic": semantic_data,
                "chromiumrl": {
                    "total": chrom_total,
                    "layout_timing": signals.get("layout_timing", 1.0),
                    "cls_attribution": signals.get("cls_attribution", 1.0),
                    "compositor": signals.get("compositor", 1.0),
                    "touch_fidelity": signals.get("touch_fidelity", 1.0),
                    "paint_time": signals.get("paint_time", 1.0),
                    "style_recalc": signals.get("style_recalc", 1.0),
                    "layer_count": signals.get("layer_count", 1.0),
                    "gpu_memory": signals.get("gpu_memory", 1.0),
                    "lcp": signals.get("lcp", 1.0),
                    "raw_paint_time_ms": signals.get("frame_metrics", {}).get("totalPaintTimeMs", 0),
                    "raw_style_recalc_ms": signals.get("frame_metrics", {}).get("totalStyleRecalcTimeMs", 0),
                    "raw_layer_count": len(signals.get("compositor_layers", [])),
                    "raw_gpu_memory_kb": signals.get("total_gpu_memory", 0) / 1024,
                    "raw_lcp_ms": signals.get("frame_metrics", {}).get("largestContentfulPaint", 0)
                },
                "ground_truth": gt_metrics,
            },
            "combined_reward": combined_reward
        }
        (instance_dir / "rewards.json").write_text(json.dumps(rewards_data, indent=2))

    # 4. Save Accessibility Tree
    if "accessibility" in signals:
        (instance_dir / "tree_agent.json").write_text(json.dumps(signals["accessibility"], indent=2))

    # 5. Save Screenshots
    import shutil
    if spec.reference_image and spec.reference_image.exists():
        shutil.copy(spec.reference_image, instance_dir / "reference_screenshot.png")
    
    generated_screenshot_path = signals.get("screenshot_path")
    if generated_screenshot_path and Path(generated_screenshot_path).exists():
        shutil.copy(generated_screenshot_path, instance_dir / "generated_screenshot.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
