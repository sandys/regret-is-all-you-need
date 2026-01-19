import ast
import re
from pathlib import Path


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _load_ast(path: str) -> ast.AST:
    return ast.parse(_read(path), filename=path)


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Class {name} not found")


def _find_method(cls: ast.ClassDef, name: str) -> ast.AST:
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"Method {cls.name}.{name} not found")


def test_aiohttp_litellm_compatibility_pins():
    """Issue #1: Ensure aiohttp + litellm pins are compatible."""
    text = _read("pyproject.toml")
    assert "aiohttp>=3.11.0" in text, "aiohttp pin missing or too old"
    assert "litellm>=1.56.0" in text, "litellm pin missing or too old"


def test_runtime_connect_is_wait_for():
    """Issue #7: runtime.connect must be wrapped in asyncio.wait_for."""
    text = _read("w8_rl/openhands/agent.py")
    assert "asyncio.wait_for(runtime.connect()" in text, "runtime.connect not wrapped in wait_for"


def test_disable_plugins_not_used():
    """Issue #3: avoid OpenHandsConfig(disable_plugins=...)."""
    for path in Path("w8_rl").rglob("*.py"):
        if "disable_plugins" in _read(str(path)):
            raise AssertionError(f"disable_plugins used in {path}")


def test_cdp_ready_checks_version_endpoint():
    """Issue #4: CDP readiness must use /json/version (browser verification)."""
    text = _read("w8_rl/browser/cdp_client.py")
    assert "/json/version" in text, "CDP wait_for_ready must hit /json/version"


def test_host_project_dir_used_for_sibling_mounts():
    """Issue #4: HOST_PROJECT_DIR should be used for host path mapping."""
    text = _read("w8_rl/openhands/agent.py")
    assert "HOST_PROJECT_DIR" in text, "HOST_PROJECT_DIR mapping missing"


def test_taskexecutor_used_in_get_swebench_image():
    """Issue #6: _get_swebench_image must use TaskExecutor, not dangling vars."""
    path = Path("w8_rl/openhands/reward_collector.py")
    tree = _load_ast(str(path))
    cls = _find_class(tree, "RewardCollector")
    method = _find_method(cls, "_get_swebench_image")
    src = ast.get_source_segment(_read(str(path)), method) or ""

    assert "TaskExecutor" in src, "_get_swebench_image must use TaskExecutor"
    assert "dockerfile_path" not in src, "Dangling dockerfile_path reference present"
    assert "task_dir" not in src, "Dangling task_dir reference present"


def test_cmd_run_action_used_for_patch_extraction():
    """Issue #8: patch extraction must use CmdRunAction (not dict actions)."""
    text = _read("w8_rl/openhands/agent.py")
    assert "CmdRunAction" in text, "CmdRunAction not used for patch extraction"
    assert '"action": "run"' not in text, "Dict-based run actions found"


def test_gold_patch_null_check():
    """Issue #9: gold_patch must be checked before strip()."""
    text = _read("w8_rl/openhands/reward_collector.py")
    assert "if gold_patch and gold_patch.strip()" in text, "gold_patch null check missing"


def test_run_all_tasks_builds_full_stack():
    """Issue #12/14: run_all_tasks must build full stack, not single container."""
    text = _read("scripts/run_all_tasks.sh")
    assert "docker compose -f \"$COMPOSE_FILE\" --profile \"$PROFILE\" build" in text
    assert "build ray-worker" not in text, "Script should not build single container"


def test_scheduler_cli_args_wired():
    """Issue #15: CLI args must be wired to RolloutConfig."""
    text = _read("w8_rl/rollout/coordinator_main.py")
    for key in [
        "scheduler_type=args.scheduler_type",
        "horizon_policy=args.horizon_policy",
        "early_stop_policy=args.early_stop_policy",
        "max_steps=args.max_steps",
        "max_episodes=args.max_episodes",
    ]:
        assert key in text, f"Missing config wiring: {key}"


def test_shds_seed_cli_exists_and_wired():
    """Issue #16: --shds-seed must exist and be wired."""
    text = _read("w8_rl/rollout/coordinator_main.py")
    assert "--shds-seed" in text, "CLI arg --shds-seed missing"
    assert "shds_seed=args.shds_seed" in text, "shds_seed not wired to config"


def test_exception_regex_patterns_are_flexible():
    """Issue #17: Regression tests must match actual error strings."""
    text = _read("tests/rollout/test_spec_rollout_regressions.py")
    assert "SHDS ratios must sum" in text, "Regression regex should match actual error"
    assert "sum to 1.0" not in text, "Overly strict regex found"


def test_policybackend_actor_is_ray_remote():
    """Issue #18: PolicyBackendActor must be a Ray actor for dashboard visibility."""
    tree = _load_ast("w8_rl/rollout/policy_backend.py")
    cls = _find_class(tree, "PolicyBackendActor")
    decorators = [ast.get_source_segment(_read("w8_rl/rollout/policy_backend.py"), d) or "" for d in cls.decorator_list]
    assert any("ray.remote" in d for d in decorators), "PolicyBackendActor missing @ray.remote decorator"


def test_inference_router_loads_screenshot_bytes_for_actor_backend():
    """Issue #19: Screenshot bytes must be loaded before sending to remote backend."""
    text = _read("w8_rl/rollout/inference_router.py")
    assert "_load_screenshot_bytes" in text, "Missing _load_screenshot_bytes helper"
    assert "batch = self._load_screenshot_bytes(batch)" in text, "Batch not preloaded with bytes"


def test_ray_init_fails_hard_when_address_set():
    """Issue #20: Ray init must fail hard if ray_address is set."""
    text = _read("w8_rl/rollout/coordinator.py")
    assert "Ray initialization failed" in text and "raise RuntimeError" in text


def test_no_direct_ray_actor_instantiation_in_tests():
    """Issue #21: Tests should not instantiate @ray.remote actors directly."""
    banned_calls = {"EnvActor", "EnvMaster", "InferenceRouter", "TrainerActor", "PolicyBackendActor"}
    for path in Path("tests").rglob("*.py"):
        tree = _load_ast(str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in banned_calls:
                    raise AssertionError(f"Direct Ray actor instantiation in {path}:{node.lineno}")


def test_no_run_in_background_for_tests():
    """Issue #23: No run_in_background=True in python source."""
    for path in Path("w8_rl").rglob("*.py"):
        if "run_in_background=True" in _read(str(path)):
            raise AssertionError(f"run_in_background=True found in {path}")


def test_run_all_tasks_has_port_and_cleanup_checks():
    """Issue #24: run_all_tasks must check ports and clean stale containers."""
    text = _read("scripts/run_all_tasks.sh")
    assert "cleanup_stale_containers" in text, "cleanup_stale_containers missing"
    assert "check_ports" in text, "check_ports missing"
    for port in ("5554", "5555", "9224", "8265", "6379"):
        assert port in text, f"Port {port} not checked in run_all_tasks.sh"


def test_test_patch_applied_before_agent_patch():
    """Issue #25: test_patch should be applied before agent patch."""
    path = Path("w8_rl/openhands/reward_collector.py")
    tree = _load_ast(str(path))
    cls = _find_class(tree, "RewardCollector")
    method = _find_method(cls, "_create_patched_container")
    src = ast.get_source_segment(_read(str(path)), method) or ""

    test_patch_idx = src.find("test_patch")
    patch_idx = src.find("patch and patch.strip()")
    assert test_patch_idx != -1 and patch_idx != -1, "Missing test_patch or patch application"
    assert test_patch_idx < patch_idx, "test_patch must be applied before agent patch"


def test_print_report_handles_optional_ground_truth_fields():
    """Issue #26: print_report must handle None clip/text_match."""
    text = _read("w8_rl/openhands/reward_collector.py")
    assert "clip_str" in text and "text_str" in text, "clip/text_match None handling missing"
    assert "open_clip unavailable" in text or "N/A" in text, "Missing None fallback messaging"


def test_design2code_semantic_reference_html_support():
    """Issue #27: Design2Code semantic reward uses reference_html_path."""
    text = _read("w8_rl/openhands/reward_collector.py")
    assert "reference_html_path" in text, "reference_html_path not used in Design2Code rewards"
    assert "compute_semantic_reward" in text, "Semantic reward computation missing"


def test_no_ray_hang_regression_tests_present():
    """Issue #28: Ray auto-init hang regression tests must exist."""
    path = Path("tests/rollout/test_coordinator_no_ray_hang.py")
    assert path.exists(), "Missing test_coordinator_no_ray_hang.py"
    text = _read(str(path))
    assert "timeout_handler" in text, "Missing timeout handler for hang detection"


def test_adb_installed_in_ray_worker():
    """Issue #29: android-tools-adb must be installed in ray-worker image."""
    text = _read("Dockerfile.ray-worker")
    assert "android-tools-adb" in text, "android-tools-adb not installed in ray-worker"


def test_no_print_in_hot_path():
    """Issue #34: No print(..., flush=True) in hot-path code.

    print() in hot paths (receive_action, submit_observation, inference loop)
    will throttle throughput and flood logs under scale. Use logger.debug instead.
    """
    hot_path_files = [
        "w8_rl/rollout/env_actor.py",
        "w8_rl/rollout/inference_router.py",
        "w8_rl/rollout/env_master.py",
    ]

    violations = []
    for file_path in hot_path_files:
        path = Path(file_path)
        if not path.exists():
            continue

        text = _read(file_path)
        for lineno, line in enumerate(text.splitlines(), 1):
            # Skip comments
            if line.strip().startswith("#"):
                continue

            # Check for print with flush=True (hot-path indicator)
            if "print(" in line and "flush=True" in line:
                violations.append(f"{file_path}:{lineno} {line.strip()}")

    assert not violations, (
        "Hot-path print() statements found (use logger.debug instead):\n"
        + "\n".join(violations)
    )
