"""
DOM structure comparison for reward computation.

Uses Chrome DevTools Protocol to capture and compare DOM trees,
providing structural similarity signals beyond pixel-level comparison.
"""

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


def flatten_dom_tree(node: Dict[str, Any], depth: int = 0) -> List[Dict[str, Any]]:
    """
    Flatten a CDP DOM node tree into a list of nodes with path info.

    Args:
        node: CDP DOM node from DOM.getDocument
        depth: Current depth in tree

    Returns:
        List of flattened node dicts with structural info
    """
    result = []

    node_info = {
        "nodeId": node.get("nodeId"),
        "nodeType": node.get("nodeType"),
        "nodeName": node.get("nodeName", "").lower(),
        "depth": depth,
        "attributes": {},
        "childCount": len(node.get("children", [])),
    }

    # Parse attributes (list of [name, value, name, value, ...])
    attrs = node.get("attributes", [])
    for i in range(0, len(attrs), 2):
        if i + 1 < len(attrs):
            node_info["attributes"][attrs[i]] = attrs[i + 1]

    result.append(node_info)

    # Recurse into children
    for child in node.get("children", []):
        result.extend(flatten_dom_tree(child, depth + 1))

    return result


def extract_dom_signature(nodes: List[Dict[str, Any]]) -> Set[str]:
    """
    Extract a set of structural signatures from DOM nodes.

    Each signature captures element type, key attributes, and depth.
    """
    signatures = set()

    for node in nodes:
        if node["nodeType"] != 1:  # Only ELEMENT_NODE
            continue

        name = node["nodeName"]
        depth = node["depth"]

        # Key attributes that define structure
        key_attrs = []
        for attr in ["id", "class", "role", "type", "name"]:
            if attr in node["attributes"]:
                val = node["attributes"][attr]
                # Normalize class (sort class names)
                if attr == "class":
                    val = " ".join(sorted(val.split()))
                key_attrs.append(f"{attr}={val}")

        sig = f"{depth}:{name}"
        if key_attrs:
            sig += f"[{','.join(sorted(key_attrs))}]"

        signatures.add(sig)

    return signatures


def compute_dom_similarity(
    gold_root: Dict[str, Any],
    current_root: Dict[str, Any],
) -> float:
    """
    Compute structural similarity between two DOM trees.

    Uses Jaccard similarity on structural signatures.

    Args:
        gold_root: Gold DOM tree from CDP DOM.getDocument
        current_root: Current DOM tree to compare

    Returns:
        Similarity score from 0.0 to 1.0
    """
    try:
        gold_nodes = flatten_dom_tree(gold_root)
        current_nodes = flatten_dom_tree(current_root)

        gold_sigs = extract_dom_signature(gold_nodes)
        current_sigs = extract_dom_signature(current_nodes)

        if not gold_sigs and not current_sigs:
            return 1.0  # Both empty
        if not gold_sigs or not current_sigs:
            return 0.0  # One empty

        # Jaccard similarity
        intersection = len(gold_sigs & current_sigs)
        union = len(gold_sigs | current_sigs)

        return intersection / union if union > 0 else 0.0

    except Exception as e:
        logger.error(f"Error computing DOM similarity: {e}")
        return 0.0


def compute_dom_element_diff(
    gold_root: Dict[str, Any],
    current_root: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute detailed element-level diff between DOM trees.

    Returns:
        Dict with:
            - similarity: float (0.0-1.0)
            - added: list of element signatures added
            - removed: list of element signatures removed
            - matched: count of matching elements
    """
    try:
        gold_nodes = flatten_dom_tree(gold_root)
        current_nodes = flatten_dom_tree(current_root)

        gold_sigs = extract_dom_signature(gold_nodes)
        current_sigs = extract_dom_signature(current_nodes)

        added = current_sigs - gold_sigs
        removed = gold_sigs - current_sigs
        matched = gold_sigs & current_sigs

        union = len(gold_sigs | current_sigs)
        similarity = len(matched) / union if union > 0 else 1.0

        return {
            "similarity": similarity,
            "added": list(added)[:20],  # Limit for readability
            "removed": list(removed)[:20],
            "matched_count": len(matched),
            "gold_count": len(gold_sigs),
            "current_count": len(current_sigs),
        }

    except Exception as e:
        logger.error(f"Error computing DOM diff: {e}")
        return {
            "similarity": 0.0,
            "added": [],
            "removed": [],
            "matched_count": 0,
            "error": str(e),
        }


async def capture_dom_tree(cdp_client) -> Optional[Dict[str, Any]]:
    """
    Capture DOM tree via CDP.

    Args:
        cdp_client: CDPClient instance

    Returns:
        DOM root node or None on error
    """
    try:
        result = await cdp_client.send("DOM.getDocument", {"depth": -1})
        return result.get("root")
    except Exception as e:
        logger.error(f"Error capturing DOM tree: {e}")
        return None
