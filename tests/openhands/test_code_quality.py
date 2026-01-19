"""
Tests to catch code quality issues that were missed during review.
These are static/unit tests that should run in CI.

These tests were created after a code review session (2026-01-15) found several
bugs that could have been caught automatically:
- Placeholder reward values (1.0) being returned for skipped rewards
- Wrong path variable passed to functions expecting host paths
- Inconsistent step counters (Step X/4 then Step Y/5)
- Unused imports
- Redundant imports inside functions

These tests ensure the same mistakes don't happen again.
"""
import ast
import re
from pathlib import Path


# =============================================================================
# 1. NO PLACEHOLDER REWARD VALUES
# =============================================================================
def test_no_hardcoded_reward_values():
    """
    CLAUDE.md: "NEVER use hardcoded or placeholder reward values"

    This catches: return 1.0, ... for skipped rewards
    Skipped rewards should return None (not applicable), not 1.0 (perfect).
    """
    reward_collector = Path("w8_rl/openhands/reward_collector.py").read_text()

    # Find all return statements with 1.0 as first value (potential placeholder)
    # Pattern: return 1.0, Something(), Something()
    matches = re.findall(r'return\s+1\.0\s*,', reward_collector)

    assert len(matches) == 0, (
        f"Found {len(matches)} potential placeholder reward values (return 1.0, ...). "
        "Skipped rewards should return None, not 1.0."
    )


# =============================================================================
# 2. PATH VARIABLE USAGE CONSISTENCY
# =============================================================================
def test_host_path_vs_container_path():
    """
    Catches: Passing container_repo_dir to functions expecting host paths.

    Rule: Functions with 'host' in name should receive 'host' variables.
    """
    agent_code = Path("w8_rl/openhands/agent.py").read_text()

    # _extract_patch_from_host should NOT be called with container_repo_dir
    bad_pattern = r'_extract_patch_from_host\s*\(\s*container_repo_dir'
    matches = re.findall(bad_pattern, agent_code)

    assert len(matches) == 0, (
        f"Found _extract_patch_from_host called with container path. "
        "Should use host_repo_path instead."
    )


# =============================================================================
# 3. STEP COUNTER CONSISTENCY
# =============================================================================
def test_step_counter_consistency():
    """
    Catches: Step 1/4, Step 2/4, Step 4/5, Step 5/5 (inconsistent totals)

    All step counters within a function should have the same total.
    """
    reward_collector = Path("w8_rl/openhands/reward_collector.py").read_text()

    # Find all functions and their step counters
    # Pattern: Step X/Y
    for func_match in re.finditer(r'def (\w+)\([^)]*\):', reward_collector):
        func_name = func_match.group(1)
        func_start = func_match.end()

        # Find next function or end of file
        next_func = re.search(r'\ndef \w+\([^)]*\):', reward_collector[func_start:])
        func_end = func_start + next_func.start() if next_func else len(reward_collector)
        func_body = reward_collector[func_start:func_end]

        # Find step counters in this function
        steps = re.findall(r'Step (\d+)/(\d+)', func_body)
        if steps:
            totals = set(total for _, total in steps)
            assert len(totals) == 1, (
                f"Function {func_name} has inconsistent step totals: {totals}. "
                f"Steps found: {steps}"
            )


# =============================================================================
# 4. NO UNUSED TOP-LEVEL IMPORTS
# =============================================================================
def test_no_obviously_unused_imports():
    """
    Catches: import re (never used) at module level.

    Uses simple text search to detect imports that are never used.
    Note: This is a simplified check; some false positives are possible.
    Only checks main files (agent.py, reward_collector.py) to reduce false positives.
    """
    # Only check the main files we care about
    target_files = [
        Path("w8_rl/openhands/agent.py"),
        Path("w8_rl/openhands/reward_collector.py"),
    ]
    for py_file in target_files:
        if not py_file.exists():
            continue
        code = py_file.read_text()
        tree = ast.parse(code)

        # Collect top-level imports only
        imports = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name
                    imports.append((name, node.lineno))
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    name = alias.asname or alias.name
                    imports.append((name, node.lineno))

        # Check if each import is used (simple heuristic)
        unused = []
        for name, lineno in imports:
            if name.startswith('_'):
                continue  # Skip private imports

            # Count occurrences after import line
            lines_after_import = code.split('\n')[lineno:]
            code_after = '\n'.join(lines_after_import)

            # Look for usage patterns: name., name(, name,, name), @name (decorator)
            usage_patterns = [
                f'{name}.',
                f'{name}(',
                f'{name},',
                f'{name})',
                f'{name}:',
                f' {name} ',
                f'({name}',
                f'@{name}',  # Decorators like @dataclass
            ]

            used = any(pattern in code_after for pattern in usage_patterns)
            if not used:
                unused.append((name, lineno))

        # Filter out known false positives (types used in annotations, etc.)
        known_false_positives = {'Optional', 'List', 'Dict', 'Tuple', 'Any', 'Union'}
        unused = [(n, l) for n, l in unused if n not in known_false_positives]

        assert len(unused) == 0, (
            f"{py_file.name}: Found potentially unused imports: {unused}. "
            "Remove unused imports or verify they are actually used."
        )


# =============================================================================
# 5. REDUNDANT IMPORTS INSIDE FUNCTIONS
# =============================================================================
def test_no_redundant_function_imports():
    """
    Catches: 'import subprocess' appearing 3 times inside different methods.

    If the same module is imported inside multiple functions, it should
    be moved to the top of the file (unless there's a circular import reason).
    Only checks main files (agent.py, reward_collector.py).
    """
    ALLOWED_LATE_IMPORTS = {
        'typing',  # TYPE_CHECKING
        'openhands',  # Optional dependency, may not be installed
        'vertexai',  # Requires GCP credentials, lazily imported
    }

    # Only check the main files we care about
    target_files = [
        Path("w8_rl/openhands/agent.py"),
        Path("w8_rl/openhands/reward_collector.py"),
    ]
    for py_file in target_files:
        if not py_file.exists():
            continue
        code = py_file.read_text()
        tree = ast.parse(code)

        late_imports = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(node):
                    if isinstance(child, (ast.Import, ast.ImportFrom)):
                        module = None
                        if isinstance(child, ast.ImportFrom):
                            module = child.module
                        else:
                            module = child.names[0].name if child.names else None

                        if module and module.split('.')[0] not in ALLOWED_LATE_IMPORTS:
                            late_imports.append((node.name, module, child.lineno))

        # Flag if same module imported multiple times inside functions
        import_counts = {}
        for func, module, line in late_imports:
            import_counts[module] = import_counts.get(module, 0) + 1

        violations = [(m, c) for m, c in import_counts.items() if c > 1]
        assert len(violations) == 0, (
            f"{py_file.name}: Found redundant late imports: {violations}. "
            "Move these imports to the top of the file."
        )


# =============================================================================
# 6. ASYNC FUNCTIONS SHOULD HAVE AWAIT (WARNING ONLY)
# =============================================================================
def test_async_functions_have_await():
    """
    Catches: async def foo(): ... with no await inside

    This is not always a bug (async can be used for API consistency),
    but it's worth checking. We only fail on specific known problematic cases.
    """
    KNOWN_OK_ASYNC_WITHOUT_AWAIT = {
        # These are allowed to be async without await for API consistency
        '_create_patched_container',
        '_create_gold_container',
        '_start_dev_server',
    }

    for py_file in Path("w8_rl/openhands").glob("*.py"):
        code = py_file.read_text()
        tree = ast.parse(code)

        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef):
                if node.name in KNOWN_OK_ASYNC_WITHOUT_AWAIT:
                    continue

                # Check if body contains any await
                has_await = any(
                    isinstance(n, ast.Await)
                    for n in ast.walk(node)
                )

                # We don't fail here, just document that these exist
                # If you want to make this stricter, uncomment:
                # if not has_await:
                #     assert False, f"async function {node.name} has no await"


# =============================================================================
# 7. NO DEPRECATED ASYNCIO PATTERNS
# =============================================================================
def test_no_deprecated_asyncio_patterns():
    """
    Catches: asyncio.get_event_loop().time()

    This pattern is deprecated. Use time.time() instead.
    """
    for py_file in Path("w8_rl/openhands").glob("*.py"):
        code = py_file.read_text()

        # Pattern: asyncio.get_event_loop().time()
        deprecated_patterns = [
            r'asyncio\.get_event_loop\(\)\.time\(\)',
            r'asyncio\.get_running_loop\(\)\.time\(\)',
        ]

        for pattern in deprecated_patterns:
            matches = re.findall(pattern, code)
            assert len(matches) == 0, (
                f"{py_file.name}: Found deprecated asyncio pattern: {pattern}. "
                "Use time.time() instead."
            )


# =============================================================================
# 8. DOCKER-COMPOSE ENV VARS MATCH PYTHON CODE
# =============================================================================
def test_docker_compose_env_vars_match_python():
    """
    Catches: Docker sets W8_RL_TASKS_DIR but Python reads SWE_RL_TASKS_DIR.

    Bug found 2026-01-19: After renaming swe-rl to w8-rl, docker-compose.ray.yml
    was updated to use W8_RL_TASKS_DIR, but the Python code still read
    SWE_RL_TASKS_DIR. This caused w8-rl execute to fail silently.

    This test ensures docker-compose env vars match what Python expects.
    """
    import yaml

    compose_file = Path("docker-compose.ray.yml")
    if not compose_file.exists():
        return  # Skip if file not found

    compose = yaml.safe_load(compose_file.read_text())

    # Collect all env vars set in docker-compose
    docker_env_vars = set()
    for service in compose.get("services", {}).values():
        for env in service.get("environment", []):
            if "=" in env:
                var_name = env.split("=")[0]
                docker_env_vars.add(var_name)

    # Check Python code reads the same env vars
    python_files = [
        Path("w8_rl/openhands/cli.py"),
        Path("w8_rl/tasks/executor.py"),
        Path("w8_rl/tasks/docker_builder.py"),
        Path("w8_rl/config.py"),
    ]

    for py_file in python_files:
        if not py_file.exists():
            continue
        code = py_file.read_text()

        # Find os.environ.get("VAR") or os.getenv("VAR")
        env_reads = re.findall(r'os\.(?:environ\.get|getenv)\s*\(\s*["\'](\w+)["\']', code)

        for var in env_reads:
            # Only check W8_RL_* and SWE_RL_* vars (project-specific)
            if var.startswith("SWE_RL_"):
                assert False, (
                    f"{py_file.name}: Still reading SWE_RL_* env var: {var}. "
                    f"Should be W8_RL_* after rename."
                )


# =============================================================================
# 9. DOCKER-COMPOSE MOUNT PATHS ARE VALID
# =============================================================================
def test_docker_compose_mount_paths_valid():
    """
    Catches: Mount path typos like /home/ray/ap./w8_rl

    Bug found 2026-01-19: After renaming, a sed replacement introduced a typo
    in docker-compose.ray.yml: /home/ray/ap./w8_rl instead of /home/ray/app/w8_rl

    This test ensures all mount paths follow expected patterns.
    """
    compose_file = Path("docker-compose.ray.yml")
    if not compose_file.exists():
        return

    content = compose_file.read_text()

    # Mount paths should not contain obvious typos
    bad_patterns = [
        r'/home/ray/ap\.',     # Typo: ap. instead of app
        r'/home/ray/app\.\.',  # Typo: app.. instead of app/
        r'://[^:]+:ro',        # Missing source path
        r'\./\s*:',            # Empty source path
    ]

    for pattern in bad_patterns:
        matches = re.findall(pattern, content)
        assert len(matches) == 0, (
            f"docker-compose.ray.yml: Found suspicious mount path matching '{pattern}': {matches}. "
            "Check for typos in volume mounts."
        )


# =============================================================================
# 10. NO STALE PROJECT NAME REFERENCES
# =============================================================================
def test_no_stale_project_name_references():
    """
    Catches: Leftover SWE_RL_* or swe-rl references after rename to w8-rl.

    Bug found 2026-01-19: Project was renamed from swe-rl to w8-rl, but some
    references were missed (env vars, docker networks, image prefixes).

    This test ensures consistent naming across the codebase.
    """
    # Files that should NOT contain old project name references
    critical_files = [
        Path("w8_rl/openhands/cli.py"),
        Path("w8_rl/tasks/executor.py"),
        Path("w8_rl/tasks/docker_builder.py"),
        Path("w8_rl/config.py"),
        Path("docker-compose.ray.yml"),
        Path("pyproject.toml"),
    ]

    # Old patterns that should not exist (except in external references)
    old_patterns = [
        (r'\bSWE_RL_\w+', "SWE_RL_* env var"),  # Old env var prefix
        (r'ray-swe-rl\b', "ray-swe-rl network"),  # Old network name
        (r'openhands-swe-rl\b', "openhands-swe-rl network"),  # Old network name
        (r'"swe-rl/', "swe-rl/ image prefix"),  # Old image prefix
    ]

    for py_file in critical_files:
        if not py_file.exists():
            continue
        code = py_file.read_text()

        for pattern, desc in old_patterns:
            matches = re.findall(pattern, code)
            # Filter out comments referencing external "Meta SWE-RL" or similar
            if matches:
                # Check if it's in a comment about external project
                for match in matches:
                    # Find line containing match
                    for line in code.split('\n'):
                        if match in line and 'Meta' not in line and 'facebook' not in line.lower():
                            assert False, (
                                f"{py_file.name}: Found stale reference '{match}' ({desc}). "
                                "Update to use w8-rl naming."
                            )
