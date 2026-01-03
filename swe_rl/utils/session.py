"""Session ID utilities for SWE-RL.

Generates unique session IDs to isolate test runs and prevent output conflicts.
Each session gets its own subdirectory for results.
"""

import hashlib
import os
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

# Global session ID (set once per process)
_session_id: Optional[str] = None


def generate_session_id() -> str:
    """Generate a unique session ID based on timestamp and machine info.

    Format: YYYYMMDD_HHMMSS_<short_hash>
    Example: 20250103_143052_a1b2c3

    The hash is derived from:
    - Timestamp (nanoseconds)
    - Hostname
    - Process ID
    - Random component from os.urandom

    Returns:
        Unique session ID string
    """
    # Timestamp component
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    # Hash components for uniqueness
    hash_input = f"{time.time_ns()}-{socket.gethostname()}-{os.getpid()}-{os.urandom(8).hex()}"
    short_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:6]

    return f"{timestamp}_{short_hash}"


def get_session_id() -> str:
    """Get the current session ID, generating one if needed.

    The session ID is generated once per process and cached.

    Returns:
        Current session ID
    """
    global _session_id
    if _session_id is None:
        _session_id = generate_session_id()
    return _session_id


def set_session_id(session_id: str) -> None:
    """Manually set the session ID.

    Useful for resuming a previous session or coordinating across processes.

    Args:
        session_id: Session ID to use
    """
    global _session_id
    _session_id = session_id


def get_session_output_dir(base_dir: str = "output", subdir: str = "") -> Path:
    """Get a session-scoped output directory.

    Creates directory structure: {base_dir}/{subdir}/{session_id}/

    Args:
        base_dir: Base output directory (default: "output")
        subdir: Optional subdirectory under base (e.g., "wootzapp_tests")

    Returns:
        Path to session-scoped output directory (created if needed)

    Example:
        >>> get_session_output_dir("output", "wootzapp_tests")
        PosixPath('output/wootzapp_tests/20250103_143052_a1b2c3')
    """
    session_id = get_session_id()

    if subdir:
        output_dir = Path(base_dir) / subdir / session_id
    else:
        output_dir = Path(base_dir) / session_id

    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def get_latest_session_dir(base_dir: str = "output", subdir: str = "") -> Optional[Path]:
    """Find the most recent session directory.

    Useful for inspecting results from the last run.

    Args:
        base_dir: Base output directory
        subdir: Optional subdirectory under base

    Returns:
        Path to most recent session directory, or None if none found
    """
    if subdir:
        search_dir = Path(base_dir) / subdir
    else:
        search_dir = Path(base_dir)

    if not search_dir.exists():
        return None

    # Session dirs match pattern: YYYYMMDD_HHMMSS_*
    session_dirs = [
        d for d in search_dir.iterdir()
        if d.is_dir() and len(d.name) >= 15 and d.name[8] == "_"
    ]

    if not session_dirs:
        return None

    # Sort by name (timestamp-based, so lexicographic = chronological)
    return sorted(session_dirs)[-1]


def cleanup_old_sessions(
    base_dir: str = "output",
    subdir: str = "",
    keep_count: int = 10
) -> int:
    """Remove old session directories, keeping the most recent ones.

    Args:
        base_dir: Base output directory
        subdir: Optional subdirectory under base
        keep_count: Number of recent sessions to keep

    Returns:
        Number of sessions removed
    """
    import shutil

    if subdir:
        search_dir = Path(base_dir) / subdir
    else:
        search_dir = Path(base_dir)

    if not search_dir.exists():
        return 0

    # Find session dirs
    session_dirs = [
        d for d in search_dir.iterdir()
        if d.is_dir() and len(d.name) >= 15 and d.name[8] == "_"
    ]

    if len(session_dirs) <= keep_count:
        return 0

    # Sort and remove oldest
    sorted_dirs = sorted(session_dirs)
    to_remove = sorted_dirs[:-keep_count]

    removed = 0
    for d in to_remove:
        try:
            shutil.rmtree(d)
            removed += 1
        except Exception:
            pass

    return removed
