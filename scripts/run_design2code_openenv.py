"""
Run a Design2Code task via the OpenEnv HTTP interface.

This script starts the OpenEnv FastAPI server in-process, then uses
W8RLEnvClient to reset + step with generated HTML.
"""

import argparse
import csv
import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List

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


def _write_step_results(
    steps_output_path: Path,
    steps_csv_path: Path,
    step_results: List[Dict[str, object]],
) -> None:
    with open(steps_output_path, "a", encoding="utf-8") as f:
        for step in step_results:
            f.write(json.dumps(step) + "\n")

    write_header = not steps_csv_path.exists()
    with open(steps_csv_path, "a", newline="", encoding="utf-8") as csvf:
        writer = csv.DictWriter(
            csvf,
            fieldnames=[
                "task_id",
                "episode",
                "step",
                "reward",
                "done",
                "termination_reason",
                "timestamp_s",
            ],
        )
        if write_header:
            writer.writeheader()
        for step in step_results:
            writer.writerow(step)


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
        "--no-start-server",
        action="store_true",
        help="Skip starting Ray Serve in-process; assume external server.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to run (default: 1)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1,
        help="Max steps per episode (Design2Code uses submit, default: 1)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/home/ray/app/output/openenv_results.jsonl",
        help="Output path for JSONL episode results",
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

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps_output_path = output_path.with_suffix(".steps.jsonl")
    steps_csv_path = output_path.with_suffix(".steps.csv")
    if output_path.exists():
        output_path.unlink()
    if steps_output_path.exists():
        steps_output_path.unlink()
    if steps_csv_path.exists():
        steps_csv_path.unlink()

    client = W8RLEnvClient(base_url=args.base_url)
    try:
        for episode in range(args.episodes):
            start = time.monotonic()

            if args.use_openhands or args.use_gemini:
                html = _generate_html_with_openhands(
                    instance_id=args.instance_id,
                    reference_image=spec.reference_image,
                    problem_statement=spec.problem_statement,
                )
            else:
                html = _load_reference_html(spec.task_dir)

            client.reset(
                instance_id=args.instance_id,
                problem_statement=spec.problem_statement,
            )
            result = client.step(W8RLAction(type="submit", content=html))

            duration_s = time.monotonic() - start
            termination_reason = (
                result.observation.metadata.get("termination_reason")
                if result.observation and result.observation.metadata
                else None
            )

            print("OpenEnv result:")
            print(f"  reward={result.reward:.4f} done={result.done}")
            _print_reward_breakdown(result.observation.metadata)

            episode_payload = {
                "task_id": args.instance_id,
                "episode": episode,
                "reward": result.reward,
                "done": result.done,
                "duration_s": duration_s,
                "termination_reason": termination_reason,
                "metadata": result.observation.metadata,
            }
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(episode_payload) + "\n")

            step_results = [
                {
                    "task_id": args.instance_id,
                    "episode": episode,
                    "step": 1,
                    "reward": result.reward,
                    "done": result.done,
                    "termination_reason": termination_reason,
                    "timestamp_s": time.time(),
                }
            ]
            _write_step_results(steps_output_path, steps_csv_path, step_results)

            if args.use_openhands or args.use_gemini:
                generated_path = output_path.with_suffix(f".episode{episode}.generated.html")
                generated_path.write_text(html, encoding="utf-8")
                print(f"  generated_html={generated_path}")
            print(f"  output_jsonl={output_path}")

    finally:
        client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
