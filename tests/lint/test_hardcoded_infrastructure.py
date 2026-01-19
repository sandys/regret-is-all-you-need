"""
Lint rule for hardcoded infrastructure strings.

Detects brittle literals like `http://localhost:3000` or `postgres://...@127.0.0.1/...`
that should be constants or environment variables.

When a violation is found, grep for the value in the codebase to find the canonical
constant rather than guessing its name.
"""

import ast
import re
from pathlib import Path
from typing import Optional


# Patterns for hardcoded infrastructure
HARDCODED_PATTERNS = {
    "localhost_url": re.compile(
        r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?(/.*)?$",
        re.IGNORECASE,
    ),
    "database_url": re.compile(
        r"^(postgresql|postgres|mysql|mongodb|redis|amqp)://.*@(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)",
        re.IGNORECASE,
    ),
    "websocket_url": re.compile(
        r"^wss?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?(/.*)?$",
        re.IGNORECASE,
    ),
    "bare_localhost_port": re.compile(
        r"^localhost:\d+$",
        re.IGNORECASE,
    ),
    "bare_ip_port": re.compile(
        r"^(127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+):\d+$",
    ),
}

# Files/directories to skip (tests, configs, examples)
SKIP_PATHS = {
    "tests/",
    "test_",
    "conftest.py",
    ".env",
    "docker-compose",
    "README",
    "CLAUDE.md",
    "example",
    "fixture",
}

# Known constants that are allowed (define infrastructure URLs in one place)
ALLOWED_CONSTANTS_FILES = {
    "w8_rl/rollout/config.py",  # RolloutConfig defaults
    "w8_rl/browser/cdp_client.py",  # CDPClient defaults
    "w8_rl/config.py",  # Top-level config
    "w8_rl/nodemanager/client.py",  # NodeManager client defaults
    "w8_rl/openhands/cli.py",  # CLI defaults
    "w8_rl/rollout/env_actor.py",  # EnvActor fallback defaults
}

# Specific allowed patterns (e.g., defaults in dataclass fields)
ALLOWED_CONTEXTS = {
    # Default values in config dataclasses are OK
    "cdp_url: str =",
    "ray_address: str =",
    "default=",
    "Default:",
    "# Default",
    # Fallback patterns with config precedence
    " or ",  # e.g., self.config.url or "http://localhost:8000"
    ".get(",  # e.g., os.environ.get("URL", "http://localhost:8000")
}


def _should_skip_file(path: Path) -> bool:
    """Check if file should be skipped from linting."""
    path_str = str(path)
    return any(skip in path_str for skip in SKIP_PATHS)


def _is_allowed_context(source_line: str) -> bool:
    """Check if the string is in an allowed context (e.g., config default)."""
    return any(ctx in source_line for ctx in ALLOWED_CONTEXTS)


def _extract_string_literals(tree: ast.AST) -> list[tuple[int, str]]:
    """Extract all string literals with their line numbers."""
    literals = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            literals.append((node.lineno, node.value))
    return literals


def _check_string(value: str) -> Optional[str]:
    """Check if a string matches any hardcoded infrastructure pattern."""
    for pattern_name, pattern in HARDCODED_PATTERNS.items():
        if pattern.match(value):
            return pattern_name
    return None


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def test_no_hardcoded_infrastructure_in_source():
    """
    Source code must not contain hardcoded infrastructure URLs.

    Hardcoded strings like `http://localhost:9224` are brittle:
    - They break when ports change
    - They can't be overridden in different environments
    - They make the codebase harder to configure

    Instead, use:
    1. Config constants (e.g., RolloutConfig.cdp_url)
    2. Environment variables (e.g., os.environ.get("CDP_URL"))
    3. Constructor parameters with defaults

    If this lint fails, grep for the value to find the canonical constant:
        rg "9224" w8_rl/
    """
    source_dirs = [Path("w8_rl")]
    violations = []

    for source_dir in source_dirs:
        if not source_dir.exists():
            continue

        for path in source_dir.rglob("*.py"):
            if _should_skip_file(path):
                continue

            # Skip files that define constants
            if str(path) in ALLOWED_CONSTANTS_FILES:
                continue

            try:
                text = _read(str(path))
                tree = ast.parse(text, filename=str(path))
            except SyntaxError:
                continue

            lines = text.splitlines()

            for lineno, value in _extract_string_literals(tree):
                pattern_name = _check_string(value)
                if not pattern_name:
                    continue

                # Check if it's in an allowed context
                if lineno <= len(lines):
                    source_line = lines[lineno - 1]
                    if _is_allowed_context(source_line):
                        continue

                violations.append(
                    f"{path}:{lineno} hardcoded {pattern_name}: {value!r}\n"
                    f"  → Use a config constant or environment variable instead.\n"
                    f"  → To find existing constants: rg {value.split('/')[-1]!r} w8_rl/"
                )

    assert not violations, (
        "Hardcoded infrastructure URLs found:\n\n" + "\n\n".join(violations)
    )


def test_no_hardcoded_ports_in_docker_compose_commands():
    """
    Shell scripts should not hardcode ports in docker commands.

    Ports like 9224, 8265, 6379 should come from variables or docker-compose.

    Exceptions:
    - Health check URLs (curl to check if service is up)
    - Log messages (echo/log_* showing URLs to user)
    - Variable assignments (defining the port is OK)
    """
    scripts_dir = Path("scripts")
    if not scripts_dir.exists():
        return

    # Common infrastructure ports
    hardcoded_port_pattern = re.compile(
        r"(localhost|127\.0\.0\.1):(9224|8265|6379|5554|5555|8000|3000)\b"
    )

    # Allowed contexts in shell scripts
    allowed_shell_contexts = [
        "curl ",  # Health checks
        "wget ",  # Health checks
        "echo ",  # Log messages
        "log_",   # Log functions
        "printf ",  # Log messages
        "# ",     # Comments
    ]

    violations = []

    for path in scripts_dir.rglob("*.sh"):
        text = _read(str(path))

        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()

            # Skip comments
            if stripped.startswith("#"):
                continue

            # Skip variable assignments (defining the port is OK)
            if "=" in line and ("PORT" in line or "URL" in line):
                continue

            # Skip allowed contexts (health checks, logs)
            if any(ctx in stripped for ctx in allowed_shell_contexts):
                continue

            match = hardcoded_port_pattern.search(line)
            if match:
                violations.append(
                    f"{path}:{lineno} hardcoded port: {match.group()}\n"
                    f"  Line: {stripped}"
                )

    assert not violations, (
        "Hardcoded ports in shell scripts:\n\n" + "\n\n".join(violations)
    )


def test_config_is_single_source_of_truth_for_urls():
    """
    RolloutConfig should define default URLs, and other code should reference it.

    This ensures there's one place to change infrastructure defaults.
    """
    config_path = Path("w8_rl/rollout/config.py")
    if not config_path.exists():
        return

    config_text = _read(str(config_path))

    # These URLs should be defined in RolloutConfig
    expected_defaults = [
        "cdp_url",  # CDP endpoint
    ]

    for field in expected_defaults:
        assert field in config_text, (
            f"RolloutConfig should define {field} as the single source of truth"
        )


def test_env_vars_used_for_external_services():
    """
    External service URLs should be configurable via environment variables.

    Check that common patterns like GOOGLE_APPLICATION_CREDENTIALS are used.
    """
    # Files that should use env vars for external services
    files_using_external_services = [
        "w8_rl/rollout/policy_backend.py",  # Gemini API
    ]

    for file_path in files_using_external_services:
        path = Path(file_path)
        if not path.exists():
            continue

        text = _read(str(path))

        # Should reference environment variables, not hardcode credentials paths
        assert "os.environ" in text or "os.getenv" in text, (
            f"{file_path} uses external services but doesn't read environment variables"
        )
