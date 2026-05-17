"""Command line entrypoints for generated 2D embodied inventory levels."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

from w8_rl.griddly.console_logging import ConsoleLogger
from w8_rl.griddly.embodied_inventory_levels import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_TASKS_DIR,
    DEFAULT_TASKS_ROOT,
    GeneratedLevel,
    TaskCreationResult,
    compute_level_metrics_with_browser,
    create_task_generation,
    extract_policy_reward_from_eval_output,
    replay_oracle_actions_with_browser,
    request_openai_levels,
    run_eval_command,
    solve_level_oracle_with_browser,
    validate_task_with_browser,
)


DEFAULT_TASK_GENERATION_PROVIDER = "OpenAI"
TASK_CREATION_ALGORITHM = (
    "GDY-derived structural validation + duplicate-board rejection + task materialization"
)
LEARNABILITY_ALGORITHM = (
    "browser CDP validation -> browser CDP oracle planner -> browser CDP oracle replay -> "
    "policy eval -> regret=oracle-policy -> p=policy/oracle -> learnability=4*p*(1-p)"
)
DEFAULT_REGRET_SCORE_ROOT = "regret_score"
DEFAULT_REGRET_SCORE_FILENAME = "regret_scores.json"
DEFAULT_ORACLE_SCORE_ROOT = "oracle_score"
DEFAULT_ORACLE_SCORE_FILENAME = "oracle_scores.json"


def load_env_file(path: Path = Path(".env")) -> None:
    """Load .env values for direct CLI use without requiring shell exports."""
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def task_generation_provider() -> str:
    return os.environ.get("TASK_GENERATION_PROVIDER", DEFAULT_TASK_GENERATION_PROVIDER)


def policy_eval_provider() -> str:
    return os.environ.get("POLICY_EVAL_PROVIDER", "Gemini via Vertex AI")


def resolved_policy_model(model_arg: str | None) -> str:
    return model_arg or os.environ.get("GEMINI_MODEL") or "framework default"


def regret_score_root() -> str:
    return os.environ.get("REGRET_SCORE_ROOT", DEFAULT_REGRET_SCORE_ROOT)


def regret_score_filename() -> str:
    return os.environ.get("REGRET_SCORE_FILENAME", DEFAULT_REGRET_SCORE_FILENAME)


def oracle_score_root() -> str:
    return os.environ.get("ORACLE_SCORE_ROOT", DEFAULT_ORACLE_SCORE_ROOT)


def oracle_score_filename() -> str:
    return os.environ.get("ORACLE_SCORE_FILENAME", DEFAULT_ORACLE_SCORE_FILENAME)


def model_dir_name(model: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip()).strip("._-")
    return cleaned or "unknown_model"


def compute_regret_score(oracle_reward: object, policy_reward: object) -> float | None:
    if oracle_reward is None or policy_reward is None:
        return None
    try:
        return float(oracle_reward) - float(policy_reward)
    except (TypeError, ValueError):
        return None


def numeric_value(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sorted_by_training_priority(results: list[dict]) -> list[dict]:
    """Sort scored tasks in the order they should be used for training."""
    def sort_key(item: dict) -> tuple:
        learnability = numeric_value(item.get("learnability"))
        regret_score = numeric_value(item.get("regret_score"))
        return (
            learnability is None,
            -learnability if learnability is not None else float("inf"),
            regret_score is None,
            regret_score if regret_score is not None else float("inf"),
            str(item.get("task_id", "")),
        )

    return sorted(
        results,
        key=sort_key,
    )


def sorted_by_regret(results: list[dict]) -> list[dict]:
    """Backward-compatible name for the regret-score training order."""
    return sorted_by_training_priority(results)


def compact_regret_record(
    result: dict,
    *,
    model: str,
    provider: str,
    algorithm: str,
    updated_at: int,
) -> dict:
    oracle_plan = result.get("oracle_plan") if isinstance(result.get("oracle_plan"), dict) else {}
    oracle = result.get("oracle") if isinstance(result.get("oracle"), dict) else {}
    validation = result.get("validation") if isinstance(result.get("validation"), dict) else {}
    return {
        "task_id": result.get("task_id"),
        "policy_model": model,
        "policy_provider": provider,
        "algorithm": algorithm,
        "regret_score": result.get("regret_score"),
        "oracle_reward": result.get("oracle_reward"),
        "policy_reward": result.get("policy_reward"),
        "policy_ratio": result.get("policy_ratio"),
        "learnability": result.get("learnability"),
        "training_priority": result.get("learnability"),
        "discarded": bool(result.get("discarded")),
        "returncode": result.get("returncode"),
        "validation_valid": validation.get("valid"),
        "oracle_valid": oracle.get("valid"),
        "oracle_action_count": len(oracle_plan.get("actions", [])) if isinstance(oracle_plan.get("actions"), list) else None,
        "issues": result.get("issues", []),
        "updated_at": updated_at,
    }


def update_regret_score_file(
    results: list[dict],
    *,
    model: str,
    provider: str,
    algorithm: str,
    root_dir: Path,
    filename: str,
) -> Path:
    updated_at = int(time.time())
    model_dir = root_dir / model_dir_name(model)
    output_path = model_dir / filename
    model_dir.mkdir(parents=True, exist_ok=True)

    existing_results: list[dict] = []
    if output_path.exists():
        try:
            existing = json.loads(output_path.read_text())
            existing_results = [
                item for item in existing.get("results", []) if isinstance(item, dict)
            ]
        except json.JSONDecodeError:
            existing_results = []

    merged = {
        str(item.get("task_id")): item
        for item in existing_results
        if item.get("task_id")
    }
    for result in results:
        task_id = result.get("task_id")
        if not task_id:
            continue
        merged[str(task_id)] = compact_regret_record(
            result,
            model=model,
            provider=provider,
            algorithm=algorithm,
            updated_at=updated_at,
        )

    sorted_results = sorted_by_training_priority(list(merged.values()))
    for rank, item in enumerate(sorted_results, start=1):
        item["training_rank"] = rank
    payload = {
        "policy_model": model,
        "policy_model_dir": model_dir.name,
        "policy_provider": provider,
        "algorithm": algorithm,
        "sort_order": "learnability_desc_then_regret_score_asc",
        "updated_at": updated_at,
        "result_count": len(sorted_results),
        "results": sorted_results,
    }
    with output_path.open("w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return output_path


def compact_oracle_record(result: dict, *, updated_at: int) -> dict:
    oracle_plan = result.get("oracle_plan") if isinstance(result.get("oracle_plan"), dict) else {}
    validation = result.get("validation") if isinstance(result.get("validation"), dict) else {}
    return {
        "task_id": result.get("task_id"),
        "oracle_score": result.get("oracle_reward"),
        "oracle_reward": result.get("oracle_reward"),
        "discarded": bool(result.get("discarded")),
        "validation_valid": validation.get("valid"),
        "oracle_plan_valid": oracle_plan.get("valid"),
        "oracle_action_count": len(oracle_plan.get("actions", [])) if isinstance(oracle_plan.get("actions"), list) else None,
        "issues": result.get("issues", []),
        "updated_at": updated_at,
    }


def update_oracle_score_file(
    results: list[dict],
    *,
    root_dir: Path,
    filename: str,
) -> Path:
    updated_at = int(time.time())
    output_path = root_dir / filename
    root_dir.mkdir(parents=True, exist_ok=True)

    existing_results: list[dict] = []
    if output_path.exists():
        try:
            existing = json.loads(output_path.read_text())
            existing_results = [
                item for item in existing.get("results", []) if isinstance(item, dict)
            ]
        except json.JSONDecodeError:
            existing_results = []

    merged = {
        str(item.get("task_id")): item
        for item in existing_results
        if item.get("task_id")
    }
    for result in results:
        task_id = result.get("task_id")
        if not task_id:
            continue
        merged[str(task_id)] = compact_oracle_record(result, updated_at=updated_at)

    sorted_results = sorted(
        merged.values(),
        key=lambda item: (
            item.get("oracle_score") is None,
            str(item.get("task_id", "")),
        ),
    )
    payload = {
        "updated_at": updated_at,
        "result_count": len(sorted_results),
        "results": sorted_results,
    }
    with output_path.open("w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return output_path


def default_cdp_url() -> str:
    configured = os.environ.get("CDP_URL")
    if configured:
        return configured.replace("http://", "ws://").replace("https://", "wss://")
    return f"ws://localhost:{os.environ.get('HOST_CDP_PORT', '9224')}"


def load_task_ids(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    task_ids = list(args.task_id or [])
    for list_path in args.task_list_file or []:
        for raw_line in Path(list_path).read_text().splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#"):
                task_ids.append(line)
    if not task_ids:
        parser.error("At least one --task-id or --task-list-file entry is required")
    return task_ids


def log_creation_result(
    logger: ConsoleLogger,
    source_label: str,
    result: TaskCreationResult,
) -> None:
    logger.info(f"{source_label} generation manifest: {result.manifest_path}")
    logger.info(f"Latest generation manifest: {result.latest_manifest_path}")

    for task in result.accepted:
        logger.ok(f"Accepted task: {task.task_id}")

    for rejected in result.rejected:
        name = rejected.get("name", "unnamed")
        issues = "; ".join(str(issue) for issue in rejected.get("issues", []))
        logger.warn(f"Rejected task candidate '{name}': {issues}")

    logger.ok(
        f"{source_label} task creation complete: "
        f"accepted={len(result.accepted)} rejected={len(result.rejected)}"
    )


def print_command_error(error: Exception) -> None:
    print(json.dumps({"created": [], "error": str(error)}, indent=2))


def create_openai_levels(argv: list[str] | None = None) -> int:
    load_env_file()
    logger = ConsoleLogger()
    parser = argparse.ArgumentParser(description="Generate 2D embodied inventory tasks with OpenAI")
    parser.add_argument("--count", type=int, required=True, help="Number of levels to request")
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
        help="OpenAI model name",
    )
    parser.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_DIR), help="Task root directory")
    parser.add_argument(
        "--manifest-dir",
        default=str(DEFAULT_MANIFEST_DIR),
        help="Directory for generation manifests",
    )
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("Set OPENAI_MODEL in .env or pass --model explicitly")

    provider = task_generation_provider()
    tasks_dir = Path(args.tasks_dir)
    manifest_dir = Path(args.manifest_dir)
    logger.step("Starting 2D embodied inventory task generation")
    logger.info(f"Provider: {provider}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Algorithm: {TASK_CREATION_ALGORITHM}")
    logger.info(f"Requested levels: {args.count}")
    logger.info(f"Task root: {tasks_dir}")
    logger.info(f"Manifest directory: {manifest_dir}")
    logger.step(
        f"Requesting {args.count} level candidate(s) from {provider} model {args.model}"
    )
    try:
        levels = request_openai_levels(count=args.count, model=args.model)
    except Exception as exc:
        logger.error(f"Task generation failed: {exc}")
        print_command_error(exc)
        return 1
    logger.ok(f"Received {len(levels)} level candidate(s) from {provider}")

    logger.step("Validating and materializing generated task folders")
    try:
        result = create_task_generation(
            levels=levels,
            tasks_dir=tasks_dir,
            manifest_dir=manifest_dir,
        )
    except Exception as exc:
        logger.error(f"Task materialization failed: {exc}")
        print_command_error(exc)
        return 1
    log_creation_result(logger, provider, result)
    created = result.accepted
    print(json.dumps({"created": [task.task_id for task in created]}, indent=2))
    return 0


def create_human_level(argv: list[str] | None = None) -> int:
    load_env_file()
    logger = ConsoleLogger()
    parser = argparse.ArgumentParser(description="Create a 2D embodied inventory task from a board string")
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

    tasks_dir = Path(args.tasks_dir)
    manifest_dir = Path(args.manifest_dir)
    logger.step("Starting human 2D embodied inventory task creation")
    logger.info("Provider: human")
    logger.info("Model: none (human-supplied board)")
    logger.info(f"Algorithm: {TASK_CREATION_ALGORITHM}")
    logger.info(f"Level name: {args.name}")
    rows = args.board.replace("\\n", "\n").replace(";", "\n").replace("/", "\n").splitlines()
    rows = [row.strip() for row in rows if row.strip()]
    logger.info(f"Board rows: {len(rows)}")
    if rows:
        logger.info(f"Board columns: {len(rows[0])}")
    logger.info(f"Task root: {tasks_dir}")
    logger.info(f"Manifest directory: {manifest_dir}")

    level = GeneratedLevel(
        name=args.name,
        board=args.board,
        source="human",
        description=args.description,
    )
    logger.step("Validating and materializing human task folder")
    try:
        result = create_task_generation(
            levels=[level],
            tasks_dir=tasks_dir,
            manifest_dir=manifest_dir,
        )
    except Exception as exc:
        logger.error(f"Task materialization failed: {exc}")
        print_command_error(exc)
        return 1
    log_creation_result(logger, "human", result)
    created = result.accepted
    if not created:
        print(json.dumps({"created": [], "error": "board did not pass validation"}, indent=2))
        return 1
    print(json.dumps({"created": [task.task_id for task in created]}, indent=2))
    return 0


def evaluate_generated_levels(argv: list[str] | None = None) -> int:
    load_env_file()
    logger = ConsoleLogger()
    parser = argparse.ArgumentParser(description="Score generated 2D embodied inventory tasks with the existing eval script")
    parser.add_argument("--task-id", action="append", default=[], help="Task ID to evaluate")
    parser.add_argument(
        "--task-list-file",
        action="append",
        default=[],
        help="Newline-delimited task IDs to evaluate",
    )
    parser.add_argument("--model", default=None, help="Gemini model passed to scripts/run_all_tasks.sh")
    parser.add_argument("--script", default="scripts/run_all_tasks.sh", help="Existing eval script path")
    parser.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_ROOT), help="Task root directory")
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
    parser.add_argument(
        "--regret-root",
        default=regret_score_root(),
        help="Root directory for persistent per-model regret score JSON",
    )
    parser.add_argument(
        "--regret-filename",
        default=regret_score_filename(),
        help="Filename for persistent per-model regret score JSON",
    )
    parser.add_argument(
        "--oracle-root",
        default=oracle_score_root(),
        help="Root directory for persistent oracle score JSON",
    )
    parser.add_argument(
        "--oracle-filename",
        default=oracle_score_filename(),
        help="Filename for persistent oracle score JSON",
    )
    args = parser.parse_args(argv)
    cdp_url = default_cdp_url()
    task_ids = load_task_ids(args, parser)
    model = resolved_policy_model(args.model)
    provider = policy_eval_provider()

    logger.step("Starting generated-task learnability scoring")
    logger.info(f"Provider: {provider}")
    logger.info(f"Policy model: {model}")
    logger.info(f"Algorithm: {LEARNABILITY_ALGORITHM}")
    logger.info(f"CDP URL: {cdp_url}")
    logger.info(f"Eval script: {args.script}")
    logger.info(f"Task root: {args.tasks_dir}")
    logger.info(f"Output JSON: {args.output_json}")
    logger.info(
        "Persistent regret JSON: "
        f"{Path(args.regret_root) / model_dir_name(model) / args.regret_filename}"
    )
    logger.info(
        "Persistent oracle JSON: "
        f"{Path(args.oracle_root) / args.oracle_filename}"
    )
    logger.info(f"Tasks to score: {len(task_ids)}")

    results = []
    for index, task_id in enumerate(task_ids, start=1):
        logger.step(f"[{index}/{len(task_ids)}] Scoring task: {task_id}")
        task_dir = Path(args.tasks_dir) / task_id
        logger.info("Running browser CDP validation")
        try:
            validation = asyncio.run(validate_task_with_browser(task_dir, cdp_url))
        except Exception as exc:
            logger.error(f"Browser CDP validation failed for {task_id}: {exc}")
            results.append(
                {
                    "task_id": task_id,
                    "discarded": True,
                    "oracle_reward": None,
                    "regret_score": None,
                    "validation_error": str(exc),
                    "issues": ["Browser CDP validation failed"],
                }
            )
            continue
        logger.info("Running browser CDP oracle planner")
        try:
            oracle_plan = asyncio.run(solve_level_oracle_with_browser(task_dir, cdp_url))
        except Exception as exc:
            logger.error(f"Browser CDP oracle planner failed for {task_id}: {exc}")
            results.append(
                {
                    "task_id": task_id,
                    "discarded": True,
                    "oracle_reward": None,
                    "regret_score": None,
                    "validation": validation,
                    "oracle_plan_error": str(exc),
                    "issues": ["Browser CDP oracle planner failed"],
                }
            )
            continue
        if not validation.get("valid") or not oracle_plan.get("valid"):
            logger.warn(
                f"Discarding {task_id}: validation_valid={validation.get('valid')} "
                f"oracle_valid={oracle_plan.get('valid')}"
            )
            results.append(
                {
                    "task_id": task_id,
                    "discarded": True,
                    "oracle_reward": None,
                    "regret_score": None,
                    "validation": validation,
                    "oracle_plan": oracle_plan,
                    "issues": ["Validation or oracle planner rejected the task"],
                }
            )
            continue

        logger.ok(
            f"Oracle planner returned {len(oracle_plan.get('actions', []))} action(s)"
        )
        logger.info("Replaying oracle actions in browser for oracle reward")
        try:
            oracle = asyncio.run(
                replay_oracle_actions_with_browser(
                    task_dir=task_dir,
                    cdp_url=cdp_url,
                    actions=list(oracle_plan["actions"]),
                )
            )
        except Exception as exc:
            logger.error(f"Oracle replay failed for {task_id}: {exc}")
            results.append(
                {
                    "task_id": task_id,
                    "discarded": True,
                    "returncode": None,
                    "oracle_reward": None,
                    "policy_reward": None,
                    "regret_score": None,
                    "validation": validation,
                    "oracle_plan": oracle_plan,
                    "oracle_replay_error": str(exc),
                    "issues": ["Oracle replay failed"],
                }
            )
            continue
        logger.ok(f"Oracle reward for {task_id}: {oracle.get('oracle_reward')}")

        logger.info(f"Running policy eval with {provider} model {model}")
        completed = run_eval_command(
            task_id=task_id,
            model=args.model,
            script_path=Path(args.script),
        )
        logger.info(f"Policy eval exit code: {completed.returncode}")
        combined_output = f"{completed.stdout}\n{completed.stderr}"
        policy_reward = extract_policy_reward_from_eval_output(combined_output)
        logger.info(f"Extracted policy reward: {policy_reward}")
        if completed.returncode != 0 or policy_reward is None:
            logger.warn(
                f"Skipping regret/learnability metrics for {task_id}: "
                f"policy_returncode={completed.returncode} policy_reward={policy_reward}"
            )
            result = {
                "task_id": task_id,
                "discarded": True,
                "returncode": completed.returncode,
                "oracle_reward": oracle.get("oracle_reward"),
                "policy_reward": policy_reward,
                "regret_score": None,
                "policy_ratio": None,
                "learnability": None,
                "validation": validation,
                "oracle": oracle,
                "oracle_plan": oracle_plan,
                "metrics": None,
                "issues": ["Policy eval did not produce a usable reward"],
            }
            if args.include_command_logs or completed.returncode != 0:
                tail = max(args.log_tail_chars, 0)
                result["stdout_tail"] = completed.stdout[-tail:] if tail else ""
                result["stderr_tail"] = completed.stderr[-tail:] if tail else ""
            results.append(result)
            continue
        metrics = None
        if policy_reward is not None and oracle.get("valid"):
            logger.info("Computing policy ratio and learnability in browser CDP")
            try:
                metrics = asyncio.run(
                    compute_level_metrics_with_browser(
                        cdp_url,
                        oracle_reward=float(oracle["oracle_reward"]),
                        policy_reward=policy_reward,
                    )
                )
                logger.ok(
                    f"Scores for {task_id}: oracle={oracle.get('oracle_reward')} "
                    f"policy={policy_reward} ratio={metrics.get('policyRatio')} "
                    f"learnability={metrics.get('learnability')}"
                )
            except Exception as exc:
                logger.error(f"Browser CDP metric computation failed for {task_id}: {exc}")
        else:
            logger.warn(
                f"Metrics unavailable for {task_id}: "
                f"policy_reward={policy_reward} oracle_valid={oracle.get('valid')}"
            )
        result = {
            "task_id": task_id,
            "discarded": not oracle.get("valid", False),
            "returncode": completed.returncode,
            "oracle_reward": oracle["oracle_reward"],
            "policy_reward": policy_reward,
            "regret_score": compute_regret_score(oracle.get("oracle_reward"), policy_reward),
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

    sorted_results = sorted_by_training_priority(results)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump({"results": sorted_results}, f, indent=2)
        f.write("\n")
    regret_output_path = update_regret_score_file(
        sorted_results,
        model=model,
        provider=provider,
        algorithm=LEARNABILITY_ALGORITHM,
        root_dir=Path(args.regret_root),
        filename=args.regret_filename,
    )
    oracle_output_path = update_oracle_score_file(
        sorted_results,
        root_dir=Path(args.oracle_root),
        filename=args.oracle_filename,
    )
    logger.ok(f"Learnability scoring complete: results={len(sorted_results)}")
    logger.info(f"Score JSON written to: {output_path}")
    logger.info(f"Persistent regret JSON updated: {regret_output_path}")
    logger.info(f"Persistent oracle JSON updated: {oracle_output_path}")
    print(json.dumps({
        "output_json": str(output_path),
        "regret_score_json": str(regret_output_path),
        "oracle_score_json": str(oracle_output_path),
        "results": sorted_results,
    }, indent=2))
    return 0 if all(result.get("discarded") or result.get("returncode") == 0 for result in results) else 1


def validate_generated_level(argv: list[str] | None = None) -> int:
    load_env_file()
    parser = argparse.ArgumentParser(description="Validate a generated 2D embodied inventory task through browser CDP")
    parser.add_argument("--task-dir", required=True, help="Generated task directory")
    args = parser.parse_args(argv)

    result = asyncio.run(validate_task_with_browser(Path(args.task_dir), default_cdp_url()))
    print(json.dumps(result, indent=2))
    return 0 if result.get("valid") else 1


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    args = list(sys.argv[1:] if argv is None else argv)
    usage = "Usage: python3 -m w8_rl.griddly.inventory_cli {openai,human,validate,score} ..."
    if not args:
        print(usage)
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
    print(usage)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
