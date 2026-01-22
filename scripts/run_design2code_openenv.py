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
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"OpenEnv server did not become healthy at {base_url}")


def _start_server() -> None:
    import uvicorn

    uvicorn.run(
        "w8_rl.openenv.server.app:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )


def _load_reference_html(task_dir: Path) -> str:
    ref_html = task_dir / "reference.html"
    if not ref_html.exists():
        raise FileNotFoundError(f"reference.html not found at {ref_html}")
    return ref_html.read_text(encoding="utf-8")


def _generate_html_with_gemini(instance_id: str, reference_image: Path, problem_statement: str) -> str:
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
        raise RuntimeError(f"Gemini generation failed: {result.error}")
    return result.patch


def _print_reward_breakdown(metadata: dict) -> None:
    bundle = metadata.get("reward_bundle")
    if not bundle:
        return
    print("  reward_breakdown=")
    print(json.dumps(bundle, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Design2Code via OpenEnv")
    parser.add_argument("--instance-id", default="design2code_0000")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--use-reference-html", action="store_true")
    parser.add_argument("--use-gemini", action="store_true")
    parser.add_argument("--run-official-eval", action="store_true")
    args = parser.parse_args()

    if args.use_reference_html and args.use_gemini:
        raise ValueError("Choose only one of --use-reference-html or --use-gemini")

    os.environ["W8RL_TASK_TYPE"] = "design2code"
    os.environ["W8RL_INSTANCE_ID"] = args.instance_id
    os.environ.setdefault("W8RL_CDP_URL", "http://android-world:9224")
    if args.run_official_eval:
        os.environ["W8RL_D2C_OFFICIAL_EVAL"] = "1"

    # Start OpenEnv server in background thread
    server_thread = threading.Thread(target=_start_server, daemon=True)
    server_thread.start()
    _wait_for_health(args.base_url)

    executor = TaskExecutor()
    spec = executor.load_task(args.instance_id)
    if not spec.reference_image:
        raise RuntimeError(f"Design2Code task missing reference image: {args.instance_id}")

    if args.use_gemini:
        html = _generate_html_with_gemini(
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
