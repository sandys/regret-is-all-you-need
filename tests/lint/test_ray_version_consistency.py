"""Lint: Ensure Ray version is consistent across Dockerfiles and pyproject.toml.

Bug history (2026-01-30):
- Ray cluster mismatch occurred because Dockerfile.ray-worker used rayproject/ray:2.53.0
  but pyproject.toml had ray[default]>=2.35.0, which could install a different version.
- This caused "Ray cluster version mismatch" errors at runtime.

This lint ensures:
1. All Dockerfiles using rayproject/ray base images use the same version
2. pyproject.toml pins ray to a compatible version (not just a minimum)
"""

import re
from pathlib import Path


def extract_ray_version_from_dockerfile(dockerfile_path: Path) -> str | None:
    """Extract Ray version from rayproject/ray base image in Dockerfile.

    Args:
        dockerfile_path: Path to Dockerfile

    Returns:
        Ray version string (e.g., "2.53.0") or None if not found
    """
    if not dockerfile_path.exists():
        return None

    content = dockerfile_path.read_text()

    # Match patterns like:
    # FROM rayproject/ray:2.53.0-py312
    # FROM rayproject/ray:2.35.0
    match = re.search(r"FROM\s+rayproject/ray:(\d+\.\d+\.\d+)", content, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def extract_ray_constraint_from_pyproject(pyproject_path: Path) -> str | None:
    """Extract Ray version constraint from pyproject.toml.

    Args:
        pyproject_path: Path to pyproject.toml

    Returns:
        Version constraint string (e.g., ">=2.35.0" or "==2.53.0") or None
    """
    if not pyproject_path.exists():
        return None

    content = pyproject_path.read_text()

    # Match patterns like:
    # "ray[default]>=2.35.0"
    # "ray>=2.35.0"
    # "ray==2.53.0"
    # "ray[default]==2.53.0"
    match = re.search(r'"ray(?:\[[^\]]+\])?([\^~<>=!]+[\d.]+(?:,[\^~<>=!]+[\d.]+)*)"', content)
    if match:
        return match.group(1)
    return None


def test_ray_versions_match_across_dockerfiles():
    """Verify all Dockerfiles use the same Ray base image version.

    Multiple Dockerfiles with different Ray versions will cause cluster
    mismatches when containers try to join the same Ray cluster.
    """
    dockerfiles = [
        Path("Dockerfile.ray-worker"),
        Path("Dockerfile.ray-worker.tinker"),
    ]

    versions = {}
    for dockerfile in dockerfiles:
        if dockerfile.exists():
            version = extract_ray_version_from_dockerfile(dockerfile)
            if version:
                versions[str(dockerfile)] = version

    if len(versions) > 1:
        unique_versions = set(versions.values())
        if len(unique_versions) > 1:
            version_list = "\n".join(f"  {k}: {v}" for k, v in versions.items())
            raise AssertionError(
                f"Ray version mismatch across Dockerfiles:\n{version_list}\n"
                "All Dockerfiles must use the same rayproject/ray version to avoid "
                "cluster version mismatch errors."
            )


def test_pyproject_ray_version_compatible_with_dockerfile():
    """Verify pyproject.toml Ray constraint is compatible with Dockerfile base image.

    If Dockerfile uses rayproject/ray:2.53.0 but pyproject.toml has ray>=2.35.0,
    pip might install a different Ray version, causing cluster mismatch.

    The pyproject.toml should either:
    1. Pin to exact version: ray[default]==2.53.0
    2. Pin to compatible minor: ray[default]~=2.53.0
    3. At minimum, require the same major.minor: ray[default]>=2.53.0
    """
    dockerfile = Path("Dockerfile.ray-worker")
    pyproject = Path("pyproject.toml")

    if not dockerfile.exists() or not pyproject.exists():
        return  # Skip if files don't exist

    dockerfile_version = extract_ray_version_from_dockerfile(dockerfile)
    if not dockerfile_version:
        return  # No Ray base image found

    constraint = extract_ray_constraint_from_pyproject(pyproject)
    if not constraint:
        raise AssertionError(
            f"pyproject.toml does not specify a Ray version constraint. "
            f"Dockerfile uses Ray {dockerfile_version}, so pyproject.toml should specify "
            f'"ray[default]>={dockerfile_version}" or "ray[default]=={dockerfile_version}"'
        )

    # Parse the Dockerfile version
    major, minor, patch = map(int, dockerfile_version.split("."))

    # Check if constraint is compatible
    # We accept:
    # - Exact match: ==2.53.0
    # - Compatible release: ~=2.53.0
    # - Greater or equal to Dockerfile version: >=2.53.0
    # We reject:
    # - Lower minimum: >=2.35.0 when Dockerfile is 2.53.0

    # Extract version from constraint
    version_match = re.search(r"(\d+)\.(\d+)\.(\d+)", constraint)
    if not version_match:
        raise AssertionError(
            f"Could not parse version from pyproject.toml constraint: {constraint}"
        )

    constraint_major = int(version_match.group(1))
    constraint_minor = int(version_match.group(2))
    constraint_patch = int(version_match.group(3))

    # If using >= constraint, the minimum version should be >= Dockerfile version
    if ">=" in constraint and "==" not in constraint:
        if (constraint_major, constraint_minor, constraint_patch) < (major, minor, patch):
            raise AssertionError(
                f"pyproject.toml Ray constraint '{constraint}' allows versions older than "
                f"Dockerfile base image ({dockerfile_version}).\n"
                f"This can cause Ray cluster version mismatch errors.\n"
                f"Fix: Update pyproject.toml to use 'ray[default]>={dockerfile_version}' "
                f"or 'ray[default]=={dockerfile_version}'"
            )

    # Check for exact match constraint
    if "==" in constraint:
        if (constraint_major, constraint_minor, constraint_patch) != (major, minor, patch):
            raise AssertionError(
                f"pyproject.toml Ray constraint '{constraint}' pins to a different version "
                f"than Dockerfile base image ({dockerfile_version}).\n"
                f"This will cause Ray cluster version mismatch errors.\n"
                f"Fix: Update either the Dockerfile to rayproject/ray:{constraint_major}.{constraint_minor}.{constraint_patch}-py312 "
                f"or pyproject.toml to 'ray[default]=={dockerfile_version}'"
            )
