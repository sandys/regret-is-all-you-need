"""
Accessibility tree comparison for reward computation.

Uses Chrome DevTools Protocol to capture and compare accessibility trees,
providing semantic similarity signals for visual bug fixing.
"""

import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


def flatten_ax_tree(node: Dict[str, Any], depth: int = 0) -> List[Dict[str, Any]]:
    """
    Flatten an accessibility tree node into a list with structural info.

    Args:
        node: CDP AXNode from Accessibility.getFullAXTree
        depth: Current depth in tree

    Returns:
        List of flattened node dicts
    """
    result = []

    # Extract key properties
    node_info = {
        "nodeId": node.get("nodeId"),
        "role": node.get("role", {}).get("value", ""),
        "name": node.get("name", {}).get("value", ""),
        "description": node.get("description", {}).get("value", ""),
        "depth": depth,
        "ignored": node.get("ignored", False),
        "childCount": len(node.get("children", [])),
    }

    # Extract important properties
    properties = {}
    for prop in node.get("properties", []):
        prop_name = prop.get("name", "")
        if prop_name in ["checked", "disabled", "expanded", "focused",
                         "hidden", "pressed", "selected", "required"]:
            properties[prop_name] = prop.get("value", {}).get("value", False)
    node_info["properties"] = properties

    result.append(node_info)

    # Recurse into children
    for child in node.get("children", []):
        result.extend(flatten_ax_tree(child, depth + 1))

    return result


def extract_ax_signature(nodes: List[Dict[str, Any]]) -> Set[str]:
    """
    Extract a set of semantic signatures from accessibility nodes.

    Each signature captures role, name, and depth to identify semantic structure.
    """
    signatures = set()

    for node in nodes:
        if node["ignored"]:
            continue

        role = node["role"]
        if not role:
            continue

        # Build signature
        parts = [f"{node['depth']}:{role}"]

        # Add name if present (truncated for comparison)
        if node["name"]:
            name = node["name"][:50]  # Truncate long names
            parts.append(f"name={name}")

        # Add key properties
        for prop, value in node["properties"].items():
            if value:  # Only include truthy properties
                parts.append(f"{prop}=true")

        sig = "|".join(parts)
        signatures.add(sig)

    return signatures


def compute_accessibility_similarity(
    gold_tree: Dict[str, Any],
    current_tree: Dict[str, Any],
) -> float:
    """
    Compute semantic similarity between two accessibility trees.

    Uses Jaccard similarity on semantic signatures.

    Args:
        gold_tree: Gold accessibility tree from CDP Accessibility.getFullAXTree
        current_tree: Current accessibility tree to compare

    Returns:
        Similarity score from 0.0 to 1.0
    """
    try:
        # Handle both single node and array of nodes
        if isinstance(gold_tree, dict):
            gold_nodes = flatten_ax_tree(gold_tree)
        else:
            gold_nodes = []
            for node in gold_tree:
                gold_nodes.extend(flatten_ax_tree(node))

        if isinstance(current_tree, dict):
            current_nodes = flatten_ax_tree(current_tree)
        else:
            current_nodes = []
            for node in current_tree:
                current_nodes.extend(flatten_ax_tree(node))

        gold_sigs = extract_ax_signature(gold_nodes)
        current_sigs = extract_ax_signature(current_nodes)

        if not gold_sigs and not current_sigs:
            return 1.0  # Both empty
        if not gold_sigs or not current_sigs:
            return 0.0  # One empty

        # Jaccard similarity
        intersection = len(gold_sigs & current_sigs)
        union = len(gold_sigs | current_sigs)

        return intersection / union if union > 0 else 0.0

    except Exception as e:
        logger.error(f"Error computing accessibility similarity: {e}")
        return 0.0


def compute_accessibility_diff(
    gold_tree: Dict[str, Any],
    current_tree: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute detailed diff between accessibility trees.

    Returns:
        Dict with:
            - similarity: float (0.0-1.0)
            - missing_roles: list of roles in gold but not current
            - extra_roles: list of roles in current but not gold
            - matched_count: count of matching elements
    """
    try:
        # Handle both single node and array of nodes
        if isinstance(gold_tree, dict):
            gold_nodes = flatten_ax_tree(gold_tree)
        else:
            gold_nodes = []
            for node in gold_tree:
                gold_nodes.extend(flatten_ax_tree(node))

        if isinstance(current_tree, dict):
            current_nodes = flatten_ax_tree(current_tree)
        else:
            current_nodes = []
            for node in current_tree:
                current_nodes.extend(flatten_ax_tree(node))

        gold_sigs = extract_ax_signature(gold_nodes)
        current_sigs = extract_ax_signature(current_nodes)

        missing = gold_sigs - current_sigs
        extra = current_sigs - gold_sigs
        matched = gold_sigs & current_sigs

        union = len(gold_sigs | current_sigs)
        similarity = len(matched) / union if union > 0 else 1.0

        # Extract role names for readability
        def extract_roles(sigs: Set[str]) -> List[str]:
            roles = []
            for sig in list(sigs)[:10]:  # Limit for readability
                parts = sig.split("|")
                if parts:
                    role_part = parts[0].split(":")[-1]
                    roles.append(role_part)
            return roles

        return {
            "similarity": similarity,
            "missing_roles": extract_roles(missing),
            "extra_roles": extract_roles(extra),
            "matched_count": len(matched),
            "gold_count": len(gold_sigs),
            "current_count": len(current_sigs),
        }

    except Exception as e:
        logger.error(f"Error computing accessibility diff: {e}")
        return {
            "similarity": 0.0,
            "missing_roles": [],
            "extra_roles": [],
            "matched_count": 0,
            "error": str(e),
        }


async def capture_accessibility_tree(cdp_client) -> Optional[Dict[str, Any]]:
    """
    Capture accessibility tree via CDP.

    Args:
        cdp_client: CDPClient instance

    Returns:
        Accessibility tree root or None on error
    """
    try:
        result = await cdp_client.send("Accessibility.getFullAXTree")
        return result.get("nodes", [])
    except Exception as e:
        logger.error(f"Error capturing accessibility tree: {e}")
        return None
