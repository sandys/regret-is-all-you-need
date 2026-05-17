"""2D Embodied Manipulation With Inventory level generation, validation, and task materialization."""

from __future__ import annotations

import json
import importlib.util
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from w8_rl.rewards.chromiumrl import extract_grid_reward_rules_from_yaml


BASE_TASK_ID = "2D_Embodied_Manipulation_With_Inventory"
TASK_FAMILY_NAME = "2D_Embodied_Manipulation_With_Inventory"
TASK_FAMILY_DISPLAY_NAME = "2D Embodied Manipulation With Inventory"
DEFAULT_TASKS_ROOT = Path("tasks")
DEFAULT_TASKS_DIR = DEFAULT_TASKS_ROOT
DEFAULT_MANIFEST_DIR = Path("generated_tasks") / TASK_FAMILY_NAME
DEFAULT_OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "")


@dataclass(frozen=True)
class GeneratedLevel:
    """A level candidate before it is written as a task."""

    name: str
    board: str
    source: str
    description: str = ""


@dataclass(frozen=True)
class CreatedTask:
    """A generated task folder accepted by local validation."""

    task_id: str
    task_dir: Path
    source: str
    board: str
    validation_issues: list[str]


@dataclass(frozen=True)
class TaskCreationResult:
    """Accepted/rejected task materialization result plus manifest paths."""

    accepted: list[CreatedTask]
    rejected: list[dict[str, Any]]
    manifest_path: Path
    latest_manifest_path: Path


def normalize_board(board: str) -> list[str]:
    """Normalize a board string into non-empty grid rows."""
    text = board.replace("\\n", "\n").replace(";", "\n").replace("/", "\n")
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if len(rows) == 1 and "," in rows[0]:
        rows = [part.strip() for part in rows[0].split(",") if part.strip()]
    return rows


def board_to_level_string(rows: list[str]) -> str:
    return "\n".join(rows)


def load_allowed_characters(base_yaml_path: Path) -> dict[str, str]:
    """Return object-name to MapCharacter mapping from a GDY file."""
    rules = extract_grid_reward_rules_from_yaml(base_yaml_path)
    object_chars = rules.get("objectChars", {})
    return {str(name): str(char) for name, char in object_chars.items()}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _object_names(value: Any) -> set[str]:
    return {str(item) for item in _as_list(value) if item is not None}


def _commands(commands: Any) -> list[dict[str, Any]]:
    return [command for command in _as_list(commands) if isinstance(command, dict)]


def _positive_reward(commands: Any) -> bool:
    for command in _commands(commands):
        if "reward" not in command:
            continue
        try:
            if float(command["reward"]) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def infer_board_constraints_from_yaml(base_yaml_path: Path) -> dict[str, Any]:
    """Infer local board constraints from the GDY instead of duplicating chars."""
    with base_yaml_path.open("r") as f:
        config = yaml.safe_load(f)

    object_chars = load_allowed_characters(base_yaml_path)
    generated_objects: set[str] = set()
    positive_reward_objects: set[str] = set()

    for action in config.get("Actions", []) or []:
        for behaviour in action.get("Behaviours", []) or []:
            if not isinstance(behaviour, dict):
                continue
            src = behaviour.get("Src", {}) or {}
            dst = behaviour.get("Dst", {}) or {}
            for side in (src, dst):
                for command in _commands(side.get("Commands")):
                    generated_objects.update(_object_names(command.get("change_to")))
            if _positive_reward(src.get("Commands")) or _positive_reward(dst.get("Commands")):
                positive_reward_objects.update(_object_names(src.get("Object")))
                positive_reward_objects.update(_object_names(dst.get("Object")))

    player = config.get("Environment", {}).get("Player", {}) or {}
    avatar_object = str(player.get("AvatarObject") or "avatar")
    non_initial_objects = generated_objects | {avatar_object, "wall", "_empty", "key", "lock"}
    required_initial_objects = [
        name
        for name in sorted(positive_reward_objects - non_initial_objects)
        if name in object_chars
    ]

    levels = config.get("Environment", {}).get("Levels", []) or []
    base_rows = normalize_board(str(levels[0])) if levels else []

    return {
        "object_chars": object_chars,
        "allowed_chars": set(object_chars.values()),
        "avatar_char": object_chars.get(avatar_object, "A"),
        "required_initial_chars": {
            object_chars[name]: name for name in required_initial_objects
        },
        "height": len(base_rows) if base_rows else None,
        "width": len(base_rows[0]) if base_rows else None,
    }


def validate_board_rows(
    rows: list[str],
    allowed_chars: set[str],
    avatar_char: str = "A",
    required_initial_chars: dict[str, str] | None = None,
) -> list[str]:
    """Local structural validation before browser/CDP validation."""
    issues: list[str] = []
    if not rows:
        return ["Board is empty"]

    width = len(rows[0])
    if width == 0:
        issues.append("Board width is zero")

    for index, row in enumerate(rows, start=1):
        if len(row) != width:
            issues.append(
                f"Row {index} has width {len(row)} but expected {width}"
            )

    unknown_chars = sorted({char for row in rows for char in row if char not in allowed_chars})
    if unknown_chars:
        issues.append(f"Unknown board characters: {''.join(unknown_chars)}")

    avatar_count = sum(row.count(avatar_char) for row in rows)
    if avatar_count != 1:
        issues.append(f"Expected exactly one avatar '{avatar_char}', found {avatar_count}")

    required_initial_chars = required_initial_chars or {}
    for char, label in sorted(required_initial_chars.items()):
        if sum(row.count(char) for row in rows) < 1:
            issues.append(f"Missing required object '{char}' ({label})")

    return issues


def task_mode_for_source(source: str) -> str:
    """Map generation source names to user-facing task mode names."""
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", source.strip().lower()).strip("_")
    if normalized in {"openai", "ai", "model"}:
        return "ai"
    if normalized in {"human", "manual"}:
        return "human"
    return normalized or "human"


def task_category_for_source(source: str) -> str:
    return TASK_FAMILY_NAME


def build_task_id(source: str, name: str, sequence: int) -> str:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    nonce = time.time_ns() % 1_000_000_000
    mode = task_mode_for_source(source)
    return f"{mode}_{timestamp}_{nonce:09d}_{sequence:03d}"


def task_key_for_dir(task_dir: Path, tasks_root: Path = DEFAULT_TASKS_ROOT) -> str:
    """Return the task id used by the runner for a physical task directory."""
    try:
        return str(task_dir.relative_to(tasks_root))
    except ValueError:
        return task_dir.name


def write_task_files(
    level: GeneratedLevel,
    task_id: str,
    rows: list[str],
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    base_tasks_dir: Path = DEFAULT_TASKS_ROOT,
    base_task_id: str = BASE_TASK_ID,
) -> CreatedTask:
    """Create a Griddly task folder from a validated level."""
    base_task_dir = base_tasks_dir / base_task_id
    base_yaml_path = base_task_dir / "griddly.yaml"
    base_metadata_path = base_task_dir / "metadata.json"
    category_name = task_category_for_source(level.source)
    task_dir = tasks_dir / category_name / task_id
    task_dir.mkdir(parents=True, exist_ok=False)
    runner_task_id = task_key_for_dir(task_dir, tasks_dir)

    for source_file in base_task_dir.iterdir():
        if source_file.name in {"griddly.yaml", "metadata.json"} or not source_file.is_file():
            continue
        shutil.copy2(source_file, task_dir / source_file.name)

    with base_yaml_path.open("r") as f:
        config = yaml.safe_load(f)

    config["Environment"]["Name"] = TASK_FAMILY_DISPLAY_NAME
    config["Environment"]["Description"] = (
        "Create the target meal through 2D embodied manipulation with inventory-style object interactions."
    )
    config["Environment"]["Levels"] = [board_to_level_string(rows)]

    with (task_dir / "griddly.yaml").open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False, width=120)

    with base_metadata_path.open("r") as f:
        metadata = json.load(f)
    metadata["instance_id"] = runner_task_id
    metadata["generated_from"] = TASK_FAMILY_DISPLAY_NAME
    metadata["generated_task_name"] = task_id
    metadata["generated_task_category"] = category_name
    metadata["generated_task_mode"] = task_mode_for_source(level.source)
    metadata["generation_source"] = level.source
    metadata["level_description"] = level.description
    metadata["game_description"] = (
        "A 2D push-and-combine grid game. The chef moves on floor cells and can push ingredients. "
        "Correct ingredient combinations transform into prepared food and give reward."
    )
    metadata["game_name"] = TASK_FAMILY_DISPLAY_NAME
    metadata["problem_statement"] = (
        "Play the generated 2D embodied manipulation level. "
        "Use inventory-style object interactions to create the target meal by pushing ingredients together in the right order."
    )

    with (task_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    source_payload = {
        "task_id": runner_task_id,
        "task_name": task_id,
        "source": level.source,
        "name": level.name,
        "description": level.description,
        "board": board_to_level_string(rows),
        "created_at": int(time.time()),
    }
    with (task_dir / "source.json").open("w") as f:
        json.dump(source_payload, f, indent=2)
        f.write("\n")

    return CreatedTask(
        task_id=runner_task_id,
        task_dir=task_dir,
        source=level.source,
        board=board_to_level_string(rows),
        validation_issues=[],
    )


def create_task_generation(
    levels: list[GeneratedLevel],
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    base_tasks_dir: Path = DEFAULT_TASKS_ROOT,
    base_task_id: str = BASE_TASK_ID,
) -> TaskCreationResult:
    """Validate candidate boards and create one task folder per valid level."""
    base_yaml_path = base_tasks_dir / base_task_id / "griddly.yaml"
    constraints = infer_board_constraints_from_yaml(base_yaml_path)
    allowed_chars = set(constraints["allowed_chars"])
    manifest_dir.mkdir(parents=True, exist_ok=True)

    accepted: list[CreatedTask] = []
    rejected: list[dict[str, Any]] = []
    seen_boards: set[str] = set()

    for index, level in enumerate(levels, start=1):
        rows = normalize_board(level.board)
        board = board_to_level_string(rows)
        issues = validate_board_rows(
            rows,
            allowed_chars,
            avatar_char=str(constraints["avatar_char"]),
            required_initial_chars=dict(constraints["required_initial_chars"]),
        )
        if board in seen_boards:
            issues.append("Duplicate board already accepted")
        if issues:
            rejected.append(
                {
                    "name": level.name,
                    "source": level.source,
                    "board": level.board,
                    "issues": issues,
                }
            )
            continue

        seen_boards.add(board)
        task_id = build_task_id(level.source, level.name, index)
        accepted.append(
            write_task_files(
                level=level,
                task_id=task_id,
                rows=rows,
                tasks_dir=tasks_dir,
                base_tasks_dir=base_tasks_dir,
                base_task_id=base_task_id,
            )
        )

    manifest = {
        "created_at": int(time.time()),
        "base_task_id": TASK_FAMILY_DISPLAY_NAME,
        "accepted": [
            {
                "task_id": task.task_id,
                "task_dir": str(task.task_dir),
                "source": task.source,
                "board": task.board,
            }
            for task in accepted
        ],
        "rejected": rejected,
    }
    manifest_path = manifest_dir / f"generation_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    latest_manifest = manifest_dir / "latest_generation.json"
    with latest_manifest.open("w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    return TaskCreationResult(
        accepted=accepted,
        rejected=rejected,
        manifest_path=manifest_path,
        latest_manifest_path=latest_manifest,
    )


def create_tasks_from_levels(
    levels: list[GeneratedLevel],
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    base_tasks_dir: Path = DEFAULT_TASKS_ROOT,
    base_task_id: str = BASE_TASK_ID,
) -> list[CreatedTask]:
    """Validate candidate boards and create one task folder per valid level."""
    return create_task_generation(
        levels=levels,
        tasks_dir=tasks_dir,
        manifest_dir=manifest_dir,
        base_tasks_dir=base_tasks_dir,
        base_task_id=base_task_id,
    ).accepted


def load_skills_text() -> str:
    constraints = infer_board_constraints_from_yaml(DEFAULT_TASKS_ROOT / BASE_TASK_ID / "griddly.yaml")
    object_chars: dict[str, str] = constraints["object_chars"]
    def label(name: str) -> str:
        return name.strip("_").replace("_", " ") or "empty"

    char_descriptions = ", ".join(
        f"{char} {label(name)}" for name, char in sorted(object_chars.items(), key=lambda item: item[1])
    )
    required = ", ".join(
        f"{char} ({label(name)})"
        for char, name in sorted(dict(constraints["required_initial_chars"]).items())
    )
    height = constraints.get("height") or 7
    width = constraints.get("width") or 14
    wall_char = object_chars.get("wall", "w")
    interior_width = max(width - 2, 0)
    wall_row = wall_char * width
    example_interior = f"{constraints['avatar_char']}{'.' * max(interior_width - 4, 0)}p.o"
    example_row = f"{wall_char}{example_interior[:interior_width].ljust(interior_width, '.')}{wall_char}"
    return (
        "You generate valid 2D embodied manipulation with inventory Griddly levels.\n"
        f"Allowed board characters are: {char_descriptions}.\n"
        "Every board must be rectangular, surrounded by walls, and contain exactly "
        f"one {constraints['avatar_char']}. It must also contain at least one of each "
        f"initial recipe object inferred from the GDY: {required}.\n"
        f"Use exactly {height} rows and exactly {width} characters per row. This is a "
        f"{height}x{width} board, not a larger board. The first and last rows must be "
        f"exactly `{wall_row}`. Every middle row must start and end with {wall_char} "
        f"and contain exactly {interior_width} interior cells between those two walls. "
        "Do not include spaces, row numbers, markdown, comments, or prose in boards.\n"
        "Return only JSON with a top-level levels array. Each level must have name, "
        f"description, and rows fields. The rows field must be an array of exactly {height} "
        f"strings. Each string must be exactly {width} characters. Example valid middle row: "
        f"`{example_row}`."
    )


def request_openai_levels(count: int, model: str = DEFAULT_OPENAI_MODEL) -> list[GeneratedLevel]:
    """Generate level candidates using the OpenAI Responses API."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAI level generation")

    prompt = (
        f"{load_skills_text()}\n\n"
        f"Generate {count} different levels. Make them solvable but varied. "
        "Before returning, count every row length and reject your own candidate unless "
        "all rows have the exact required length."
    )
    payload = {
        "model": model,
        "input": prompt,
        "text": {"format": {"type": "json_object"}},
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI request failed: HTTP {exc.code}: {body}") from exc

    text_chunks: list[str] = []
    for item in response_payload.get("output", []):
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                text_chunks.append(content.get("text", ""))
    response_text = "\n".join(text_chunks).strip()
    if not response_text:
        raise RuntimeError("OpenAI response did not contain output_text")

    data = json.loads(response_text)
    levels = data.get("levels", [])
    if not isinstance(levels, list):
        raise RuntimeError("OpenAI response JSON must contain a levels array")

    generated: list[GeneratedLevel] = []
    for index, item in enumerate(levels, start=1):
        if not isinstance(item, dict):
            continue
        board_value = item.get("board")
        rows_value = item.get("rows")
        if isinstance(rows_value, list):
            board = "\n".join(str(row) for row in rows_value)
        else:
            board = str(board_value or "")
        generated.append(
            GeneratedLevel(
                name=str(item.get("name") or f"openai_{index:03d}"),
                board=board,
                source="openai",
                description=str(item.get("description") or ""),
            )
        )
    return generated[:count]


def run_eval_command(
    task_id: str,
    model: str | None = None,
    script_path: Path = Path("scripts/run_all_tasks.sh"),
) -> subprocess.CompletedProcess[str]:
    """Run the existing framework eval command for a generated task."""
    command = [str(script_path), "--task", task_id]
    if model:
        command.extend(["--model", model])
    env = os.environ.copy()
    env.setdefault("KEEP_STACK", "1")
    return subprocess.run(command, text=True, capture_output=True, check=False, env=env)


def extract_policy_reward_from_eval_output(output: str) -> float | None:
    """Extract the summed Griddly reward from scripts/run_all_tasks.sh output."""
    grid_reward_values = [
        float(match.group(1))
        for match in re.finditer(r"\(Grid:\s*([-+]?\d+(?:\.\d+)?)", output)
    ]
    if grid_reward_values:
        return sum(grid_reward_values)

    reward_values: list[float] = []
    patterns = [
        r"\[GriddlyEnv\]\s+Reward:\s*([-+]?\d+(?:\.\d+)?)",
        r"\[GriddlyEnv\]\s+Final Reward:\s*([-+]?\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, output):
            reward_values.append(float(match.group(1)))
    if reward_values:
        return sum(reward_values)

    total_match = re.search(r'"total_reward"\s*:\s*([-+]?\d+(?:\.\d+)?)', output)
    if total_match:
        return float(total_match.group(1))
    return None


def _metadata_set(task_dir: Path, key: str, default: list[str]) -> set[str]:
    metadata_path = task_dir / "metadata.json"
    if not metadata_path.exists():
        return set(default)
    with metadata_path.open("r") as f:
        metadata = json.load(f)
    value = metadata.get(key, default)
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {str(item) for item in value}
    return set(default)


def _load_cdp_client_class():
    """Load CDPClient without importing w8_rl.browser package side effects."""
    cdp_client_path = Path(__file__).resolve().parents[1] / "browser" / "cdp_client.py"
    spec = importlib.util.spec_from_file_location("w8_rl_browser_cdp_client", cdp_client_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load CDP client from {cdp_client_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CDPClient


def load_first_level_rows(task_dir: Path) -> list[str]:
    with (task_dir / "griddly.yaml").open("r") as f:
        config = yaml.safe_load(f)
    levels = config.get("Environment", {}).get("Levels", [])
    if not levels:
        raise RuntimeError(f"No levels found in {task_dir / 'griddly.yaml'}")
    return normalize_board(str(levels[0]))


async def validate_task_with_browser(task_dir: Path, cdp_url: str) -> dict[str, Any]:
    """Validate a generated task through ChromiumRL.validateGridLevel."""
    CDPClient = _load_cdp_client_class()
    rules = extract_grid_reward_rules_from_yaml(task_dir / "griddly.yaml")
    rows = load_first_level_rows(task_dir)
    cdp = CDPClient(cdp_url.replace("http://", "ws://").replace("https://", "wss://"))
    await cdp.connect()
    target_id = None
    try:
        target = await cdp.send("Target.createTarget", {"url": "about:blank"})
        target_id = target.get("targetId")
        attached = await cdp.send(
            "Target.attachToTarget",
            {"targetId": target_id, "flatten": True},
        )
        session_id = attached.get("sessionId")
        await cdp.send("Page.enable", {}, session_id=session_id)
        await cdp.send("DOM.enable", {}, session_id=session_id)
        await cdp.send("Runtime.enable", {}, session_id=session_id)
        await cdp.send("ChromiumRL.enable", {}, session_id=session_id)
        return await cdp.chromium_rl_validate_grid_level(
            level_grid=rows,
            rules_json=json.dumps(rules),
            avatar_char="A",
            session_id=session_id,
        )
    finally:
        if target_id:
            await cdp.close_target(target_id)
        await cdp.close()


async def solve_level_oracle_with_browser(task_dir: Path, cdp_url: str) -> dict[str, Any]:
    """Ask ChromiumRL.solveGridOracle to generate oracle actions inside the browser."""
    CDPClient = _load_cdp_client_class()
    rules = extract_grid_reward_rules_from_yaml(task_dir / "griddly.yaml")
    rows = load_first_level_rows(task_dir)
    win_chars = "".join(sorted(_metadata_set(task_dir, "win_chars", ["m"])))
    traversable_chars = "".join(sorted(_metadata_set(task_dir, "traversable_chars", [".", "k"])))
    blocking_chars = "".join(sorted(_metadata_set(task_dir, "blocking_chars", ["w", "l"])))

    cdp = CDPClient(cdp_url.replace("http://", "ws://").replace("https://", "wss://"))
    await cdp.connect()
    target_id = None
    try:
        target = await cdp.send("Target.createTarget", {"url": "about:blank"})
        target_id = target.get("targetId")
        attached = await cdp.send(
            "Target.attachToTarget",
            {"targetId": target_id, "flatten": True},
        )
        session_id = attached.get("sessionId")
        await cdp.send("Page.enable", {}, session_id=session_id)
        await cdp.send("Runtime.enable", {}, session_id=session_id)
        await cdp.send("ChromiumRL.enable", {}, session_id=session_id)
        result = await cdp.chromium_rl_solve_grid_oracle(
            level_grid=rows,
            rules_json=json.dumps(rules),
            avatar_char="A",
            win_chars=win_chars or "m",
            traversable_chars=traversable_chars or ".k",
            blocking_chars=blocking_chars or "wl",
            max_steps=100,
            session_id=session_id,
        )
        result["source"] = "cdp_solve_grid_oracle"
        return result
    finally:
        if target_id:
            await cdp.close_target(target_id)
        await cdp.close()


async def compute_level_metrics_with_browser(
    cdp_url: str,
    oracle_reward: float,
    policy_reward: float,
) -> dict[str, Any]:
    """Compute policy ratio and learnability through ChromiumRL.computeLevelMetrics."""
    CDPClient = _load_cdp_client_class()
    cdp = CDPClient(cdp_url.replace("http://", "ws://").replace("https://", "wss://"))
    await cdp.connect()
    target_id = None
    try:
        target = await cdp.send("Target.createTarget", {"url": "about:blank"})
        target_id = target.get("targetId")
        attached = await cdp.send(
            "Target.attachToTarget",
            {"targetId": target_id, "flatten": True},
        )
        session_id = attached.get("sessionId")
        await cdp.send("Page.enable", {}, session_id=session_id)
        await cdp.send("Runtime.enable", {}, session_id=session_id)
        await cdp.send("ChromiumRL.enable", {}, session_id=session_id)
        return await cdp.chromium_rl_compute_level_metrics(
            oracle_reward=oracle_reward,
            policy_reward=policy_reward,
            session_id=session_id,
        )
    finally:
        if target_id:
            await cdp.close_target(target_id)
        await cdp.close()


def _push_task_config_to_android(task_dir: Path, android_container: str = "griddly-android-world") -> None:
    dest_dir = "/storage/emulated/0/Android/data/com.wootzapp.web/files/griddly"
    yaml_path = task_dir / "griddly.yaml"
    subprocess.run(
        ["docker", "exec", android_container, "adb", "shell", "pm", "clear", "com.wootzapp.web"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(["docker", "cp", str(yaml_path), f"{android_container}:/tmp/griddly.yaml"], check=True)
    subprocess.run(
        ["docker", "exec", android_container, "adb", "shell", "mkdir", "-p", dest_dir],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "docker",
            "exec",
            android_container,
            "adb",
            "push",
            "/tmp/griddly.yaml",
            f"{dest_dir}/griddly.yaml",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


async def replay_oracle_actions_with_browser(
    task_dir: Path,
    cdp_url: str,
    actions: list[str],
    android_container: str | None = None,
) -> dict[str, Any]:
    """Replay an oracle action sequence in the real browser and sum CDP grid rewards."""
    android_container = android_container or os.environ.get("ANDROID_CONTAINER", "griddly-android-world")
    _push_task_config_to_android(task_dir, android_container=android_container)

    CDPClient = _load_cdp_client_class()
    cdp = CDPClient(
        cdp_url.replace("http://", "ws://").replace("https://", "wss://"),
        use_browser_websocket=False,
    )
    keycodes = {
        "w": "51",
        "up": "51",
        "a": "29",
        "left": "29",
        "s": "47",
        "down": "47",
        "d": "32",
        "right": "32",
    }
    total_reward = 0.0
    step_rewards: list[float] = []
    final_grid: list[str] = []
    rules = extract_grid_reward_rules_from_yaml(task_dir / "griddly.yaml")
    win_chars = _metadata_set(task_dir, "win_chars", ["m"])

    await cdp.wait_for_ready(timeout=120)
    await cdp.cleanup_stale_tabs()
    await cdp.connect()
    try:
        await cdp.send("Page.enable")
        await cdp.send("Runtime.enable")
        await cdp.send("ChromiumRL.enable")
        await cdp.navigate("wootzapp://wootz-griddly", wait_time=5.0)
        await asyncio.sleep(2.0)
        await cdp.chromium_rl_load_grid_reward_rules(json.dumps(rules))
        previous = await cdp.chromium_rl_capture_grid_state(selector="#game-state")
        previous_grid = previous.get("grid", [])

        for action in actions:
            keycode = keycodes.get(action)
            if keycode is None:
                raise RuntimeError(f"Unsupported oracle action: {action}")
            subprocess.run(
                [
                    "docker",
                    "exec",
                    android_container,
                    "adb",
                    "-s",
                    "emulator-5554",
                    "shell",
                    "input",
                    "keyevent",
                    keycode,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            await asyncio.sleep(0.35)
            current = await cdp.chromium_rl_capture_grid_state(selector="#game-state")
            current_grid = current.get("grid", [])
            reward_result = await cdp.chromium_rl_compute_grid_reward(
                previous_grid=previous_grid,
                current_grid=current_grid,
            )
            step_reward = float(reward_result.get("reward", 0.0))
            step_rewards.append(step_reward)
            total_reward += step_reward
            previous_grid = current_grid
            final_grid = current_grid
            if any(char in "".join(current_grid) for char in win_chars):
                break

        solved = any(char in "".join(final_grid) for char in win_chars)
        return {
            "valid": solved and total_reward > 0,
            "oracle_reward": total_reward,
            "actions": actions,
            "actions_executed": len(step_rewards),
            "step_rewards": step_rewards,
            "final_grid": final_grid,
            "source": "cdp_replay",
            "issues": [] if solved else ["Oracle replay did not reach a win character"],
        }
    finally:
        await cdp.close()
