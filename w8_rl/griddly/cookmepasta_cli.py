"""Command line entrypoints for generated CookMePasta levels."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from w8_rl.griddly.cookmepasta_levels import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TASKS_DIR,
    GeneratedLevel,
    compute_level_metrics_with_browser,
    create_tasks_from_levels,
    extract_policy_reward_from_eval_output,
    replay_oracle_actions_with_browser,
    request_openai_levels,
    run_eval_command,
    solve_level_oracle_with_browser,
    validate_task_with_browser,
)


def create_openai_levels(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate CookMePasta tasks with OpenAI")
    parser.add_argument("--count", type=int, required=True, help="Number of levels to request")
    parser.add_argument("--model", default=DEFAULT_OPENAI_MODEL, help="OpenAI model name")
    parser.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_DIR), help="Task root directory")
    parser.add_argument(
        "--manifest-dir",
        default=str(DEFAULT_MANIFEST_DIR),
        help="Directory for generation manifests",
    )
    args = parser.parse_args(argv)

    levels = request_openai_levels(count=args.count, model=args.model)
    created = create_tasks_from_levels(
        levels=levels,
        tasks_dir=Path(args.tasks_dir),
        manifest_dir=Path(args.manifest_dir),
    )
    print(json.dumps({"created": [task.task_id for task in created]}, indent=2))
    return 0


def create_human_level(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a CookMePasta task from a board string")
    parser.add_argument("--board", required=True, help="Board rows separated by newlines, semicolons, or slashes")
    parser.add_argument("--name", default="human_level", help="Human-readable level name")
    parser.add_argument("--description", default="", help="Level description")
    parser.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_DIR), help="Task root directory")
    parser.add_argument(
        "--manifest-dir",
        default=str(DEFAULT_MANIFEST_DIR),
        help="Directory for generation manifests",
    )
    args = parser.parse_args(argv)

    level = GeneratedLevel(
        name=args.name,
        board=args.board,
        source="human",
        description=args.description,
    )
    created = create_tasks_from_levels(
        levels=[level],
        tasks_dir=Path(args.tasks_dir),
        manifest_dir=Path(args.manifest_dir),
    )
    if not created:
        print(json.dumps({"created": [], "error": "board did not pass validation"}, indent=2))
        return 1
    print(json.dumps({"created": [task.task_id for task in created]}, indent=2))
    return 0


def evaluate_generated_levels(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score generated CookMePasta tasks with the existing eval script")
    parser.add_argument("--task-id", action="append", required=True, help="Task ID to evaluate")
    parser.add_argument("--model", default=None, help="Gemini model passed to scripts/run_all_tasks.sh")
    parser.add_argument("--script", default="scripts/run_all_tasks.sh", help="Existing eval script path")
    parser.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_DIR), help="Task root directory")
    parser.add_argument("--cdp-url", default="ws://localhost:9224", help="Browser CDP URL for metrics")
    parser.add_argument(
        "--include-command-logs",
        action="store_true",
        help="Include eval stdout/stderr tails in the score JSON. By default, logs are kept out of successful results.",
    )
    parser.add_argument(
        "--log-tail-chars",
        type=int,
        default=1200,
        help="Maximum stdout/stderr characters to keep when command logs are included or a run fails.",
    )
    parser.add_argument(
        "--output-json",
        default=str(DEFAULT_MANIFEST_DIR / "latest_scores.json"),
        help="Where to write command results",
    )
    args = parser.parse_args(argv)

    results = []
    for task_id in args.task_id:
        task_dir = Path(args.tasks_dir) / task_id
        validation = asyncio.run(validate_task_with_browser(task_dir, args.cdp_url))
        oracle_plan = asyncio.run(solve_level_oracle_with_browser(task_dir, args.cdp_url))
        if not validation.get("valid") or not oracle_plan.get("valid"):
            results.append(
                {
                    "task_id": task_id,
                    "discarded": True,
                    "validation": validation,
                    "oracle_plan": oracle_plan,
                }
            )
            continue

        completed = run_eval_command(
            task_id=task_id,
            model=args.model,
            script_path=Path(args.script),
        )
        combined_output = f"{completed.stdout}\n{completed.stderr}"
        policy_reward = extract_policy_reward_from_eval_output(combined_output)
        oracle = asyncio.run(
            replay_oracle_actions_with_browser(
                task_dir=task_dir,
                cdp_url=args.cdp_url,
                actions=list(oracle_plan["actions"]),
            )
        )
        metrics = None
        if policy_reward is not None and oracle.get("valid"):
            metrics = asyncio.run(
                compute_level_metrics_with_browser(
                    args.cdp_url,
                    oracle_reward=float(oracle["oracle_reward"]),
                    policy_reward=policy_reward,
                )
            )
        result = {
            "task_id": task_id,
            "discarded": not oracle.get("valid", False),
            "returncode": completed.returncode,
            "oracle_reward": oracle["oracle_reward"],
            "policy_reward": policy_reward,
            "policy_ratio": metrics.get("policyRatio") if metrics else None,
            "learnability": metrics.get("learnability") if metrics else None,
            "validation": validation,
            "oracle": oracle,
            "oracle_plan": oracle_plan,
            "metrics": metrics,
        }
        if args.include_command_logs or completed.returncode != 0:
            tail = max(args.log_tail_chars, 0)
            result["stdout_tail"] = completed.stdout[-tail:] if tail else ""
            result["stderr_tail"] = completed.stderr[-tail:] if tail else ""
        results.append(result)

    sorted_results = sorted(
        results,
        key=lambda item: (
            item.get("learnability") is None,
            item.get("learnability") if item.get("learnability") is not None else float("inf"),
        ),
    )

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump({"results": sorted_results}, f, indent=2)
        f.write("\n")
    print(json.dumps({"output_json": str(output_path), "results": sorted_results}, indent=2))
    return 0 if all(result.get("discarded") or result.get("returncode") == 0 for result in results) else 1


def validate_generated_level(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a generated CookMePasta task through browser CDP")
    parser.add_argument("--task-dir", required=True, help="Generated task directory")
    parser.add_argument("--cdp-url", default="ws://localhost:9224", help="Browser CDP URL")
    args = parser.parse_args(argv)

    result = asyncio.run(validate_task_with_browser(Path(args.task_dir), args.cdp_url))
    print(json.dumps(result, indent=2))
    return 0 if result.get("valid") else 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("Usage: python3 -m w8_rl.griddly.cookmepasta_cli {openai,human,validate,score} ...")
        return 2

    command, remaining = args[0], args[1:]
    if command == "openai":
        return create_openai_levels(remaining)
    if command == "human":
        return create_human_level(remaining)
    if command == "score":
        return evaluate_generated_levels(remaining)
    if command == "validate":
        return validate_generated_level(remaining)

    print(f"Unknown command: {command}")
    print("Usage: python3 -m w8_rl.griddly.cookmepasta_cli {openai,human,validate,score} ...")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
