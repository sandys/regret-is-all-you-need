"""
Patch similarity reward using Meta's swerl library.

Compares agent's code changes (git diff) to ground-truth gold patch
from SWE-bench using Meta's SWE-RL reward function.

Source: https://github.com/facebookresearch/swe-rl
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


@dataclass
class PatchSimilarityReward:
    """
    Patch similarity computed via Meta's swerl library.

    Attributes:
        similarity: Main reward score (0.0-1.0)
        file_similarities: Per-file breakdown from swerl metadata
        gold_files: Files modified in gold patch
        agent_files: Files modified in agent diff
        issues: Any errors or warnings encountered
    """
    # Main reward (0.0 - 1.0)
    similarity: float = 0.0

    # Per-file breakdown from swerl metadata
    file_similarities: Dict[str, float] = field(default_factory=dict)

    # Metadata
    gold_files: List[str] = field(default_factory=list)
    agent_files: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for logging/serialization."""
        return {
            "similarity": self.similarity,
            "file_similarities": self.file_similarities,
            "gold_files": self.gold_files,
            "agent_files": self.agent_files,
            "issues": self.issues,
        }


def _extract_files_from_patch(patch: str) -> List[str]:
    """
    Extract file paths from a unified diff.

    Args:
        patch: Unified diff string

    Returns:
        List of file paths modified in the patch
    """
    files = []
    for line in patch.split("\n"):
        # Look for --- a/path/to/file or +++ b/path/to/file
        if line.startswith("--- a/") or line.startswith("+++ b/"):
            path = line[6:]  # Remove "--- a/" or "+++ b/"
            if path and path not in files and path != "/dev/null":
                files.append(path)
        # Also handle diff --git a/path b/path format
        elif line.startswith("diff --git"):
            parts = line.split()
            if len(parts) >= 4:
                # Extract from "diff --git a/path b/path"
                a_path = parts[2][2:] if parts[2].startswith("a/") else parts[2]
                if a_path and a_path not in files:
                    files.append(a_path)
    return files


def compute_patch_similarity(
    gold_patch: str,
    agent_diff: str,
) -> PatchSimilarityReward:
    """
    Compute patch similarity using Meta's swerl library.

    Args:
        gold_patch: Ground-truth unified diff from SWE-bench
        agent_diff: Agent's git diff output

    Returns:
        PatchSimilarityReward with similarity score and metadata
    """
    result = PatchSimilarityReward()

    # Extract file lists for metadata
    result.gold_files = _extract_files_from_patch(gold_patch) if gold_patch else []
    result.agent_files = _extract_files_from_patch(agent_diff) if agent_diff else []

    # Handle edge cases
    if not gold_patch:
        result.issues.append("No gold patch provided")
        return result

    if not agent_diff:
        result.issues.append("No agent diff - no changes made")
        return result

    try:
        # Import swerl dynamically to handle missing dependency gracefully
        import swerl.core.reward as swerl_reward

        # Use Meta's calculate_reward_unidiff
        # Takes lists of unified diff strings
        reward, metadata = swerl_reward.calculate_reward_unidiff(
            oracle_patches=[gold_patch],
            pred_patches=[agent_diff]
        )

        result.similarity = float(reward)

        # Extract per-file similarities from metadata if available
        if metadata and "similarities" in metadata:
            for item in metadata["similarities"]:
                path = item.get("path", "unknown")
                sim = item.get("similarity", 0.0)
                result.file_similarities[path] = float(sim)

        logger.debug(
            f"Patch similarity: {result.similarity:.3f} "
            f"(files: {len(result.gold_files)} gold, {len(result.agent_files)} agent)"
        )

    except ImportError as e:
        result.issues.append(f"swerl not installed: {e}")
        logger.warning(f"swerl library not available: {e}")
        result.similarity = 0.0

    except Exception as e:
        result.issues.append(f"swerl error: {str(e)}")
        logger.error(f"Error computing patch similarity: {e}")
        result.similarity = 0.0

    return result


def compute_file_overlap(gold_files: List[str], agent_files: List[str]) -> float:
    """
    Compute Jaccard similarity of modified file sets.

    Useful as a quick heuristic when swerl is unavailable.

    Args:
        gold_files: Files modified in gold patch
        agent_files: Files modified in agent diff

    Returns:
        Jaccard similarity (0.0-1.0)
    """
    if not gold_files and not agent_files:
        return 1.0  # Both empty = perfect match

    gold_set = set(gold_files)
    agent_set = set(agent_files)

    intersection = len(gold_set & agent_set)
    union = len(gold_set | agent_set)

    return intersection / union if union > 0 else 0.0


def get_patch_issues(reward: PatchSimilarityReward) -> List[str]:
    """
    Get human-readable issues from patch similarity computation.

    Args:
        reward: PatchSimilarityReward to analyze

    Returns:
        List of issue strings
    """
    issues = list(reward.issues)

    # Add analysis of file overlap
    if reward.gold_files and reward.agent_files:
        gold_set = set(reward.gold_files)
        agent_set = set(reward.agent_files)

        missing = gold_set - agent_set
        extra = agent_set - gold_set

        if missing:
            issues.append(f"Missing files: {', '.join(sorted(missing))}")
        if extra:
            issues.append(f"Extra files modified: {', '.join(sorted(extra))}")

    elif reward.gold_files and not reward.agent_files:
        issues.append(f"Expected changes to: {', '.join(reward.gold_files)}")

    return issues
