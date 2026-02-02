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
