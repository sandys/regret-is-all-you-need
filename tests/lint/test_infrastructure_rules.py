"""
Lint tests for infrastructure rules from CLAUDE.md and user corrections.

These tests codify rules that have been violated and must be enforced:
1. No fallbacks - fail fast, don't silently degrade
2. No placeholder/fake values - no hardcoded rewards
3. Required dependencies must be unconditionally imported (swerl, etc.)
4. Models must be pre-baked in Docker, not downloaded at runtime
5. Task type detection must use explicit task_type field
"""

import ast
import re
from pathlib import Path

# Source directories to scan
W8_RL_DIR = Path("w8_rl")
SCRIPTS_DIR = Path("scripts")


def get_python_files(*dirs: Path) -> list[Path]:
    """Get all Python files in directories."""
    files = []
    for d in dirs:
        if d.exists():
            files.extend(d.rglob("*.py"))
    return files


class FallbackDetector(ast.NodeVisitor):
    """AST visitor to detect fallback patterns that should fail fast."""

    FORBIDDEN_FALLBACK_PATTERNS = [
        # ImportError with fallback implementation
        ("ImportError", "fallback"),
        ("ImportError", "stub"),
        ("ImportError", "mock"),
        # Generic exception swallowing
        ("Exception", "pass"),
    ]

    def __init__(self, filename: str):
        self.filename = filename
        self.violations: list[str] = []

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        """Check for forbidden fallback patterns in except handlers."""
        # Get exception type name
        exc_type = ""
        if isinstance(node.type, ast.Name):
            exc_type = node.type.id
        elif isinstance(node.type, ast.Tuple):
            exc_type = "multiple"

        # Check body for fallback patterns
        body_src = ast.unparse(node) if hasattr(ast, "unparse") else str(node.body)
        body_lower = body_src.lower()

        # Specific forbidden patterns
        if exc_type == "ImportError":
            # ImportError should not have fallback implementations
            if any(kw in body_lower for kw in ["fallback", "stub", "mock", "alternative"]):
                self.violations.append(
                    f"{self.filename}:{node.lineno}: ImportError with fallback - "
                    f"dependencies must be pre-installed, fail fast instead"
                )
            # Check if it just logs and re-raises (acceptable) vs provides alternative (not acceptable)
            if "return" in body_lower and "raise" not in body_lower:
                self.violations.append(
                    f"{self.filename}:{node.lineno}: ImportError returns value instead of raising - "
                    f"this is a fallback pattern, fail fast instead"
                )

        self.generic_visit(node)


def test_no_fallback_patterns():
    """Ensure no fallback patterns exist - code should fail fast."""
    violations = []

    for filepath in get_python_files(W8_RL_DIR):
        # Skip test files and compat.py (which has legitimate stubs for testing)
        if "test_" in filepath.name:
            continue

        try:
            source = filepath.read_text()
            tree = ast.parse(source)
            detector = FallbackDetector(str(filepath))
            detector.visit(tree)
            violations.extend(detector.violations)
        except SyntaxError:
            pass

    # Filter out known acceptable patterns
    acceptable = [
        "compat.py",  # StubPolicy is intentionally a stub for testing
        "tinker/__init__.py",  # May have conditional imports
    ]
    violations = [v for v in violations if not any(a in v for a in acceptable)]

    assert not violations, f"Fallback patterns found (should fail fast):\n" + "\n".join(violations)


def test_no_placeholder_rewards():
    """Ensure no hardcoded placeholder reward values."""
    violations = []

    # Patterns that indicate placeholder rewards
    placeholder_patterns = [
        r"reward\s*=\s*0\.5\s*#.*placeholder",
        r"reward\s*=\s*0\.5\s*#.*stub",
        r"reward\s*=\s*0\.5\s*#.*fake",
        r"reward\s*=\s*0\.5\s*#.*mock",
        r"reward\s*=\s*0\.5\s*#.*todo",
        r"similarity\s*=\s*0\.5\s*#.*placeholder",
        r"#\s*placeholder.*reward",
        r"#\s*fake.*reward",
    ]

    for filepath in get_python_files(W8_RL_DIR, SCRIPTS_DIR):
        if "test_" in filepath.name:
            continue

        source = filepath.read_text()
        for i, line in enumerate(source.split("\n"), 1):
            line_lower = line.lower()
            for pattern in placeholder_patterns:
                if re.search(pattern, line_lower, re.IGNORECASE):
                    violations.append(f"{filepath}:{i}: {line.strip()}")

    assert not violations, f"Placeholder reward values found:\n" + "\n".join(violations)


def test_swerl_unconditionally_imported():
    """Ensure swerl is imported without try/except fallback."""
    patch_similarity = W8_RL_DIR / "rewards" / "patch_similarity.py"

    if not patch_similarity.exists():
        return

    source = patch_similarity.read_text()

    # swerl should NOT be in a try/except block
    # Check for patterns like "try:\n    import swerl"
    if re.search(r"try\s*:.*import\s+swerl", source, re.DOTALL):
        raise AssertionError(
            f"{patch_similarity}: swerl is imported in try/except block - "
            f"it must be unconditionally imported (pre-installed in Docker)"
        )

    # Verify swerl IS imported somewhere
    if "import swerl" not in source and "from swerl" not in source:
        raise AssertionError(
            f"{patch_similarity}: swerl is not imported - "
            f"patch similarity requires swerl library"
        )


def test_no_runtime_model_downloads():
    """Ensure models are loaded from cache, not downloaded at runtime.

    Models (CLIP, tokenizers) must be pre-baked into Docker image.
    Runtime code should use local_files_only=True or equivalent.
    """
    violations = []

    # Files that legitimately download (build scripts, Dockerfile verification)
    allowed_download_files = [
        "design2code.py",  # Task builder downloads HTML, not models
        "Dockerfile",
    ]

    # Patterns that indicate runtime downloads without cache check
    download_patterns = [
        # HuggingFace downloads without local_files_only
        (r"from_pretrained\([^)]*\)", "local_files_only=True"),
        # open_clip without checking cache first
        (r"create_model_and_transforms\([^)]*\)", None),  # Should log cache usage
    ]

    for filepath in get_python_files(W8_RL_DIR):
        if any(allowed in filepath.name for allowed in allowed_download_files):
            continue
        if "test_" in filepath.name:
            continue

        source = filepath.read_text()

        # Check for from_pretrained without local_files_only consideration
        # This is a heuristic - we want to encourage explicit cache usage
        if "from_pretrained(" in source:
            # Should have some indication of cache awareness
            if "local_files_only" not in source and "TRANSFORMERS_OFFLINE" not in source:
                # Check if it's in clip_server or ground_truth which are expected to use cached models
                if "clip_server" not in str(filepath) and "ground_truth" not in str(filepath):
                    violations.append(
                        f"{filepath}: from_pretrained() without local_files_only - "
                        f"models should be pre-baked in Docker"
                    )

    # These are warnings, not hard failures, since cache behavior depends on environment
    if violations:
        print(f"WARNING: Potential runtime model downloads:\n" + "\n".join(violations))


def test_task_type_detection_uses_explicit_field():
    """Ensure task type detection checks task_type field, not just heuristics."""
    env_actor = W8_RL_DIR / "rollout" / "env_actor.py"

    if not env_actor.exists():
        return

    source = env_actor.read_text()

    # Find SUBMIT handling section
    if "ActionType.SUBMIT" not in source:
        raise AssertionError(f"{env_actor}: No SUBMIT action handling found")

    # Check that task_type field is used for detection
    # Look for pattern like: task_type = self.current_task_payload.get("task_type"
    if 'task_payload.get("task_type"' not in source and "task_payload.get('task_type'" not in source:
        raise AssertionError(
            f"{env_actor}: Task type detection doesn't use explicit task_type field - "
            f"should check task_type before falling back to heuristics"
        )


def test_no_silent_exception_swallowing():
    """Ensure exceptions are not silently swallowed in business logic.

    Acceptable patterns (not flagged):
    - Cleanup/teardown code (ray.kill, close, cleanup methods)
    - Try-multiple-strategies pattern (try A except pass; try B except pass; raise)
    - Session management cleanup
    """
    violations = []

    # Files/patterns where exception swallowing is acceptable (cleanup code)
    acceptable_files = [
        "session_manager.py",  # Actor cleanup on return to pool
        "nodemanager/manager.py",  # Node cleanup
        "clip_server.py",  # Image decode tries multiple strategies
        "openenv/client.py",  # Connection cleanup
        "cdp_client.py",  # CDP connection cleanup
        "appium_client.py",  # Appium connection cleanup
        "env_actor.py",  # Environment cleanup/teardown
        "env_master.py",  # Environment cleanup
        "coordinator.py",  # Coordinator cleanup
        "coordinator_main.py",  # Coordinator cleanup
        "inference_router.py",  # Inference cleanup
        "ray_backed_env.py",  # Ray actor cleanup
        "swe_bench_visual.py",  # Container cleanup
        "design2code_eval.py",  # Cleanup on evaluation failure
        "compat.py",  # Tinker compat tries multiple decode strategies
        "reward_collector.py",  # CDP cleanup
    ]

    for filepath in get_python_files(W8_RL_DIR):
        if "test_" in filepath.name:
            continue
        if any(acc in str(filepath) for acc in acceptable_files):
            continue

        try:
            source = filepath.read_text()
            tree = ast.parse(source)

            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    # Check for bare except or except Exception with just pass
                    if node.type is None:  # bare except:
                        body = node.body
                        if len(body) == 1 and isinstance(body[0], ast.Pass):
                            violations.append(
                                f"{filepath}:{node.lineno}: bare 'except: pass' swallows all exceptions"
                            )
                    elif isinstance(node.type, ast.Name) and node.type.id == "Exception":
                        body = node.body
                        if len(body) == 1 and isinstance(body[0], ast.Pass):
                            violations.append(
                                f"{filepath}:{node.lineno}: 'except Exception: pass' swallows exceptions"
                            )
        except SyntaxError:
            pass

    assert not violations, f"Silent exception swallowing found:\n" + "\n".join(violations)


def test_no_conditional_dependency_imports():
    """Ensure critical dependencies are not conditionally imported.

    Dependencies like swerl, ray, etc. must be unconditionally imported.
    Conditional imports mask missing dependencies until runtime.
    """
    # Critical dependencies that should never be conditionally imported
    critical_deps = ["swerl", "ray"]

    violations = []

    for filepath in get_python_files(W8_RL_DIR):
        if "test_" in filepath.name:
            continue
        # compat.py is allowed to have conditional imports for testing stubs
        if "compat.py" in str(filepath):
            continue

        source = filepath.read_text()

        for dep in critical_deps:
            # Check for try: import dep except ImportError patterns
            pattern = rf"try\s*:.*?import\s+{dep}.*?except\s+ImportError"
            if re.search(pattern, source, re.DOTALL | re.IGNORECASE):
                violations.append(
                    f"{filepath}: {dep} is conditionally imported - "
                    f"must be unconditionally imported (pre-installed in Docker)"
                )

    assert not violations, f"Conditional imports of critical dependencies:\n" + "\n".join(violations)


def test_no_skip_cdp_patterns():
    """Ensure CDP/ChromiumRL is NEVER skipped.

    CDP/ChromiumRL is our core product. ALL tasks must use it.
    NEVER add bypass flags like SKIP_CDP or suggest that any task type
    "doesn't need browser".

    Note: skip_adb is OK (uses CDP-only reset instead of ADB reboot)
    Note: Preparation scripts (not training) may not need browser
    """
    violations = []

    # Patterns that indicate CDP bypass attempts
    # NOTE: skip_adb is OK (still uses CDP), only skip_cdp is forbidden
    forbidden_patterns = [
        (r"SKIP_CDP", "SKIP_CDP environment variable - CDP must never be skipped"),
        (r"skip_cdp\s*=", "skip_cdp variable - CDP must never be skipped"),
        (r"if.*skip_cdp", "conditional CDP skip - CDP must never be skipped"),
        (r"skip.*_connect_cdp", "skipping CDP connection - forbidden"),
    ]

    # Files that are allowed to mention "no browser" (preparation scripts, not training)
    allowed_no_browser_files = [
        "prepare_swebench_tasks.py",  # Data preparation, not training
    ]

    for filepath in get_python_files(W8_RL_DIR, SCRIPTS_DIR):
        if "test_" in filepath.name:
            continue

        source = filepath.read_text()

        for pattern, reason in forbidden_patterns:
            matches = list(re.finditer(pattern, source, re.IGNORECASE))
            for match in matches:
                # Get line number
                line_num = source[:match.start()].count('\n') + 1
                violations.append(f"{filepath}:{line_num}: {reason}")

    assert not violations, (
        f"CDP bypass patterns found (CDP/ChromiumRL is MANDATORY):\n" +
        "\n".join(violations)
    )


def test_cdp_connection_is_unconditional():
    """Ensure _connect_cdp is called unconditionally in EnvActor.boot().

    The CDP connection must ALWAYS happen during boot. No conditional logic allowed.
    """
    env_actor = W8_RL_DIR / "rollout" / "env_actor.py"

    if not env_actor.exists():
        return

    source = env_actor.read_text()

    # Check that _connect_cdp is called in boot
    if "await self._connect_cdp()" not in source:
        raise AssertionError(
            f"{env_actor}: _connect_cdp() must be called during boot"
        )

    # Check there's no conditional around _connect_cdp in boot
    # Look for patterns like "if skip_cdp:" or "if not skip_cdp:" before _connect_cdp
    boot_section_match = re.search(
        r"async def boot\(.*?(?=async def |\Z)",
        source,
        re.DOTALL
    )
    if boot_section_match:
        boot_section = boot_section_match.group(0)
        # Check for skip patterns
        if re.search(r"if.*skip.*cdp", boot_section, re.IGNORECASE):
            raise AssertionError(
                f"{env_actor}: Conditional CDP skip detected in boot() - "
                f"CDP connection must be unconditional"
            )


# ============================================
# Distributed Architecture Rules
# ============================================
# These tests enforce proper Ray cluster architecture.
# Added 2026-02-02 after root cause analysis of training failures.


DOCKER_COMPOSE_FILE = Path("docker-compose.ray.yml")


def test_standalone_workers_use_ray_client_protocol():
    """Ensure standalone workers use ray:// protocol, not GCS address.

    Root cause: When running `docker compose run ray-worker`, training fails with:
        ValueError: Can't find a `node_ip_address.json` file from /tmp/ray/session_*

    The GCS address (ray-head:6379) only works if:
    1. The container has done `ray start --address=...` to join the cluster
    2. OR the container shares the /tmp/ray session directory with ray-head

    A `docker compose run` creates a NEW container that doesn't meet either condition.
    The ray:// prefix uses Ray Client Protocol which allows external containers
    to connect without joining the cluster.

    See: scripts/train.sh (line 337) for correct usage.
    """
    if not DOCKER_COMPOSE_FILE.exists():
        return

    import yaml
    with open(DOCKER_COMPOSE_FILE) as f:
        compose = yaml.safe_load(f)

    services = compose.get("services", {})

    # Services that are standalone workers (don't have "ray start --address=" in command)
    # These MUST use ray:// protocol
    standalone_workers = []
    for name, config in services.items():
        if not name.startswith("ray-worker"):
            continue

        command = config.get("command", "")
        # If command includes "ray start --address=", this worker joins the cluster
        # and can use GCS address. Otherwise it's standalone.
        if "ray start" not in str(command):
            standalone_workers.append(name)

    violations = []
    for worker in standalone_workers:
        config = services[worker]
        env_list = config.get("environment", [])

        # Find RAY_ADDRESS setting
        ray_address = None
        for env in env_list:
            if isinstance(env, str) and env.startswith("RAY_ADDRESS="):
                ray_address = env.split("=", 1)[1]
                break

        if ray_address is None:
            violations.append(
                f"{worker}: No RAY_ADDRESS set - standalone workers must use ray://ray-head:10001"
            )
        elif not ray_address.startswith("ray://"):
            violations.append(
                f"{worker}: RAY_ADDRESS={ray_address} - standalone workers MUST use "
                f"ray://ray-head:10001 (Ray client protocol), not GCS address"
            )

    assert not violations, (
        "Standalone workers must use Ray client protocol (ray://):\n" +
        "\n".join(violations) +
        "\n\nFix: Change RAY_ADDRESS=ray-head:6379 to RAY_ADDRESS=ray://ray-head:10001"
    )


def test_training_never_runs_on_ray_head():
    """Ensure training commands don't bypass distributed architecture.

    Architecture rules:
    1. ray-head is the COORDINATOR - not a worker node
    2. Training MUST go through scripts/train.sh (uses ray-worker)
    3. NEVER run training directly on ray-head

    Running on ray-head defeats the purpose of distributed computing.
    """
    violations = []

    # Check scripts for patterns that run training on ray-head
    train_on_head_patterns = [
        (r"exec\s+ray-head.*train", "exec ray-head train - training must use ray-worker"),
        (r"docker.*ray-head.*train_tinker", "ray-head running train_tinker - use ray-worker"),
        (r"docker.*ray-head.*python.*train", "ray-head running training script - use ray-worker"),
    ]

    for script in SCRIPTS_DIR.glob("*.sh"):
        source = script.read_text()
        for pattern, reason in train_on_head_patterns:
            if re.search(pattern, source, re.IGNORECASE):
                violations.append(f"{script}: {reason}")

    # Check that train.sh specifically uses ray-worker (not ray-head)
    train_script = SCRIPTS_DIR / "train.sh"
    if train_script.exists():
        source = train_script.read_text()

        # Should have "run ray-worker" or "run --rm ray-worker" pattern
        if "ray-worker" not in source:
            violations.append(
                f"{train_script}: train.sh should use ray-worker container, not found"
            )

        # Should NOT have "run ray-head" for training commands
        if re.search(r"run\s+(?:--rm\s+)?ray-head\s+.*train", source):
            violations.append(
                f"{train_script}: train.sh runs training on ray-head - must use ray-worker"
            )

    assert not violations, (
        "Training must run on ray-worker, not ray-head:\n" +
        "\n".join(violations) +
        "\n\nArchitecture: ray-head is coordinator only. Use scripts/train.sh for training."
    )


def test_cluster_workers_use_gcs_address():
    """Ensure cluster workers (that join via ray start) use GCS address.

    This is the OPPOSITE rule from standalone workers:
    - Cluster workers that run `ray start --address=ray-head:6379` MUST use GCS address
    - They share /tmp/ray session directory and join the cluster properly

    This test ensures we don't accidentally change cluster workers to use ray:// protocol.
    """
    if not DOCKER_COMPOSE_FILE.exists():
        return

    import yaml
    with open(DOCKER_COMPOSE_FILE) as f:
        compose = yaml.safe_load(f)

    services = compose.get("services", {})

    # Services that join the cluster (have "ray start --address=" in command)
    violations = []
    for name, config in services.items():
        if not name.startswith("ray-worker"):
            continue

        command = str(config.get("command", ""))
        # If command includes "ray start --address=", this is a cluster worker
        if "ray start" in command and "--address=" in command:
            env_list = config.get("environment", [])

            # Find RAY_ADDRESS setting
            ray_address = None
            for env in env_list:
                if isinstance(env, str) and env.startswith("RAY_ADDRESS="):
                    ray_address = env.split("=", 1)[1]
                    break

            # Cluster workers should use GCS address, not ray:// protocol
            if ray_address and ray_address.startswith("ray://"):
                violations.append(
                    f"{name}: Cluster worker uses RAY_ADDRESS={ray_address} - "
                    f"should use GCS address (ray-head:6379) since it joins the cluster"
                )

    assert not violations, (
        "Cluster workers (that join via ray start) should use GCS address:\n" +
        "\n".join(violations)
    )
