import ast
import re
from pathlib import Path


def _load_ast(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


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


def _class_annassign_names(cls: ast.ClassDef) -> set[str]:
    names = set()
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def test_taskspec_reference_html_path_fields():
    """Static equivalent of Design2Code dataflow tests."""
    path = Path("w8_rl/tasks/spec.py")
    tree = _load_ast(path)
    cls = _find_class(tree, "TaskSpec")
    fields = _class_annassign_names(cls)

    assert "reference_html_path" in fields, "TaskSpec missing reference_html_path field"
    assert "reference_html" not in fields, "TaskSpec must not expose deprecated reference_html"


def test_taskspec_from_dict_uses_reference_html_path():
    """Ensure from_dict loads reference_html_path and not reference_html."""
    text = Path("w8_rl/tasks/spec.py").read_text(encoding="utf-8")
    assert "reference_html_path" in text, "reference_html_path not referenced in TaskSpec"
    # Require absence of the deprecated standalone name, but allow reference_html_path.
    assert re.search(r"\breference_html\b", text) is None, "reference_html should not appear in TaskSpec"


def test_taskspec_is_design2code_property_checks_task_type_or_prefix():
    """Ensure is_design2code considers task_type or instance_id prefix."""
    path = Path("w8_rl/tasks/spec.py")
    tree = _load_ast(path)
    cls = _find_class(tree, "TaskSpec")
    method = _find_method(cls, "is_design2code")
    src = ast.get_source_segment(path.read_text(encoding="utf-8"), method) or ""

    assert "task_type" in src, "is_design2code must check task_type"
    assert "instance_id" in src, "is_design2code must check instance_id prefix"
    assert "design2code_" in src, "is_design2code must check design2code_ prefix"


def test_reward_collector_visual_test_url_logic_present():
    """Static check for visual_test_url handling in RewardCollector."""
    text = Path("w8_rl/openhands/reward_collector.py").read_text(encoding="utf-8")
    assert "visual_test_url" in text, "RewardCollector must reference visual_test_url"
    assert "urlparse" in text, "Full URL handling should use urlparse"
    assert "visual_test_url.startswith" in text, "visual_test_url full URL check missing"


def test_reward_collector_url_ready_statuses():
    """Static check that 200/301/302/403 are accepted and 404 is not."""
    text = Path("w8_rl/openhands/reward_collector.py").read_text(encoding="utf-8")
    match = re.search(r"resp\.status in \(([^)]*)\)", text)
    assert match, "URL readiness status tuple not found"
    statuses = match.group(1)
    for status in ("200", "301", "302", "403"):
        assert status in statuses, f"URL readiness must accept {status}"
    assert "404" not in statuses, "URL readiness must not accept 404"


def test_reward_collector_django_migrate_present():
    """Static check that Django migration is invoked before runserver."""
    text = Path("w8_rl/openhands/reward_collector.py").read_text(encoding="utf-8")
    assert "django/django" in text, "Django repo guard missing"
    assert "manage.py" in text and "migrate" in text, "Django migrate command missing"


def test_reward_collector_workdir_mapping():
    """Static check for canary/design2code -> /app, swe-bench -> /testbed."""
    text = Path("w8_rl/openhands/reward_collector.py").read_text(encoding="utf-8")
    assert "canary_" in text, "Workdir mapping should check canary_ prefix"
    assert "design2code_" in text, "Workdir mapping should check design2code_ prefix"
    assert 'return "/app"' in text, "Workdir mapping must return /app for local tasks"
    assert 'return "/testbed"' in text, "Workdir mapping must return /testbed for SWE-bench"


def _assert_no_semaphore_in_init(path: Path, class_name: str) -> None:
    tree = _load_ast(path)
    cls = _find_class(tree, class_name)
    init = _find_method(cls, "__init__")
    for node in ast.walk(init):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"Semaphore", "Lock"}:
                raise AssertionError(f"{class_name}.__init__ must not create {node.func.attr}")


def test_rate_limiter_lazy_semaphore():
    """Static check for lazy semaphore creation in RateLimiter."""
    _assert_no_semaphore_in_init(Path("w8_rl/rollout/policy_backend.py"), "RateLimiter")


def test_local_vlm_backend_lazy_semaphore():
    """Static check for lazy semaphore creation in LocalVLMBackend."""
    _assert_no_semaphore_in_init(Path("w8_rl/rollout/policy_backend.py"), "LocalVLMBackend")


def _assert_signature_has_param(path: Path, class_name: str, method: str, param: str) -> None:
    tree = _load_ast(path)
    cls = _find_class(tree, class_name)
    fn = _find_method(cls, method)
    params = [arg.arg for arg in fn.args.args]
    assert param in params, f"{class_name}.{method} missing param {param}"


def test_test_patch_params_present():
    """Static check for test_patch propagation in RewardCollector and evaluator."""
    path = Path("w8_rl/openhands/reward_collector.py")
    _assert_signature_has_param(path, "RewardCollector", "collect", "test_patch")
    _assert_signature_has_param(path, "RewardCollector", "_collect_test_reward", "test_patch")
    _assert_signature_has_param(path, "RewardCollector", "_create_patched_container", "test_patch")

    eval_path = Path("w8_rl/openhands/evaluator.py")
    _assert_signature_has_param(eval_path, "OpenHandsEvaluator", "evaluate_instance", "test_patch")


def test_reward_bundle_validation_strings_present():
    """Static check for validation error strings used in RewardBundle.validate."""
    text = Path("w8_rl/openhands/reward_collector.py").read_text(encoding="utf-8")
    assert "Semantic reward missing" in text, "RewardBundle.validate should report missing semantic"
    assert "Ground truth metrics missing" in text, "RewardBundle.validate should report missing ground truth"


def test_local_task_dockerfiles_install_git():
    """Static check for git install/init/commit in local task Dockerfiles."""
    tasks_dir = Path("tasks")
    for task_name in [
        "canary_click",
        "canary_scroll",
        "canary_type",
        "design2code_0000",
        "design2code_0001",
        "design2code_0002",
        "design2code_0003",
        "design2code_0004",
    ]:
        dockerfile_path = tasks_dir / task_name / "Dockerfile"
        if not dockerfile_path.exists():
            continue
        content = dockerfile_path.read_text(encoding="utf-8")
        assert "apt-get" in content and "git" in content, f"{task_name}/Dockerfile must install git"
        assert "git init" in content, f"{task_name}/Dockerfile must git init"
        assert "git commit" in content, f"{task_name}/Dockerfile must create initial commit"


def test_rollout_config_defaults_static():
    """Static check for RolloutConfig defaults that gate CDP isolation."""
    text = Path("w8_rl/rollout/config.py").read_text(encoding="utf-8")
    assert "workers_per_node: int = 1" in text, "RolloutConfig default workers_per_node must be 1"
    assert (
        'cdp_isolation: Literal["single_worker", "per_worker_tabs"] = "single_worker"'
        in text
    ), "RolloutConfig default cdp_isolation must be single_worker"


def test_cli_workers_per_node_default_static():
    """Static check for CLI default matching RolloutConfig."""
    text = Path("w8_rl/rollout/coordinator_main.py").read_text(encoding="utf-8")
    assert "--workers-per-node" in text, "CLI must expose --workers-per-node"
    assert "default=1" in text, "CLI --workers-per-node default must be 1"
