"""
Run a Design2Code task via the SkyRL BaseTextEnv interface.
"""

import argparse
import asyncio
import os
from pathlib import Path
import json

from w8_rl.openhands.agent import OpenHandsAgent
from w8_rl.skyrl.env.design2code_env import Design2CodeSkyRLEnv
from w8_rl.tasks.executor import TaskExecutor


def _load_reference_html(task_dir: Path) -> str:
    ref_html = task_dir / "reference.html"
    if not ref_html.exists():
        raise FileNotFoundError(f"reference.html not found at {ref_html}")
    return ref_html.read_text(encoding="utf-8")


def _generate_html_with_gemini(instance_id: str, reference_image: Path, problem_statement: str) -> str:
    agent = OpenHandsAgent()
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
    parser = argparse.ArgumentParser(description="Run Design2Code via SkyRL interface")
    parser.add_argument("--instance-id", default="design2code_0000")
    parser.add_argument("--use-reference-html", action="store_true")
    parser.add_argument("--use-gemini", action="store_true")
    parser.add_argument("--run-official-eval", action="store_true")
    args = parser.parse_args()

    if args.use_reference_html and args.use_gemini:
        raise ValueError("Choose only one of --use-reference-html or --use-gemini")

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

    env = Design2CodeSkyRLEnv(
        instance_id=args.instance_id,
        cdp_url=os.environ.get("W8RL_CDP_URL", "http://android-world:9224"),
        run_official_eval=args.run_official_eval,
    )
    prompt, meta = env.init([{"role": "user", "content": spec.problem_statement}])
    result = env.step(html)
    env.close()

    print("SkyRL result:")
    print(f"  reward={result['reward']:.4f} done={result['done']}")
    _print_reward_breakdown(result.get("metadata") or {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
