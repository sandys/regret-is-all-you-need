"""
Layout comparison for reward computation.

Uses DOMSnapshot and element bounding rectangles to compare
visual layout between gold and current states.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class BoundingRect:
    """Element bounding rectangle."""
    x: float
    y: float
    width: float
    height: float

    @classmethod
    def from_list(cls, rect: List[float]) -> "BoundingRect":
        """Create from [x, y, width, height] list."""
        if len(rect) >= 4:
            return cls(x=rect[0], y=rect[1], width=rect[2], height=rect[3])
        return cls(0, 0, 0, 0)

    def area(self) -> float:
        """Calculate area."""
        return self.width * self.height

    def center(self) -> Tuple[float, float]:
        """Get center point."""
        return (self.x + self.width / 2, self.y + self.height / 2)

    def distance_to(self, other: "BoundingRect") -> float:
        """Calculate distance between centers."""
        cx1, cy1 = self.center()
        cx2, cy2 = other.center()
        return ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5

    def iou(self, other: "BoundingRect") -> float:
        """Calculate Intersection over Union."""
        # Calculate intersection
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.width, other.x + other.width)
        y2 = min(self.y + self.height, other.y + other.height)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        union = self.area() + other.area() - intersection

        return intersection / union if union > 0 else 0.0


def extract_layout_nodes(snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract layout nodes from DOMSnapshot.captureSnapshot result.

    Args:
        snapshot: CDP DOMSnapshot.captureSnapshot result

    Returns:
        List of nodes with layout information
    """
    nodes = []

    documents = snapshot.get("documents", [])
    if not documents:
        return nodes

    doc = documents[0]
    layout = doc.get("layout", {})

    node_indices = layout.get("nodeIndex", [])
    bounds = layout.get("bounds", [])
    styles = layout.get("styles", [])

    # Match indices with bounds
    for i, node_idx in enumerate(node_indices):
        if i < len(bounds):
            bound = bounds[i]
            node_info = {
                "nodeIndex": node_idx,
                "bounds": BoundingRect.from_list(bound),
            }
            if i < len(styles):
                node_info["styles"] = styles[i]
            nodes.append(node_info)

    return nodes


def compute_layout_similarity(
    gold_snapshot: Dict[str, Any],
    current_snapshot: Dict[str, Any],
    iou_threshold: float = 0.5,
) -> float:
    """
    Compute layout similarity between two DOM snapshots.

    Uses IoU (Intersection over Union) to match elements and
    compute overall layout similarity.

    Args:
        gold_snapshot: Gold DOMSnapshot.captureSnapshot result
        current_snapshot: Current DOMSnapshot.captureSnapshot result
        iou_threshold: Minimum IoU to consider elements matched

    Returns:
        Similarity score from 0.0 to 1.0
    """
    try:
        gold_nodes = extract_layout_nodes(gold_snapshot)
        current_nodes = extract_layout_nodes(current_snapshot)

        if not gold_nodes and not current_nodes:
            return 1.0
        if not gold_nodes or not current_nodes:
            return 0.0

        # Match nodes by best IoU
        matched_count = 0
        used_current = set()

        for gold in gold_nodes:
            gold_bounds = gold["bounds"]
            if gold_bounds.area() < 1:  # Skip invisible elements
                continue

            best_iou = 0.0
            best_idx = -1

            for i, current in enumerate(current_nodes):
                if i in used_current:
                    continue
                current_bounds = current["bounds"]
                iou = gold_bounds.iou(current_bounds)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_iou >= iou_threshold:
                matched_count += 1
                used_current.add(best_idx)

        # Calculate similarity
        visible_gold = sum(1 for n in gold_nodes if n["bounds"].area() >= 1)
        if visible_gold == 0:
            return 1.0

        return matched_count / visible_gold

    except Exception as e:
        logger.error(f"Error computing layout similarity: {e}")
        return 0.0


def compute_layout_shift_score(
    gold_snapshot: Dict[str, Any],
    current_snapshot: Dict[str, Any],
    max_shift: float = 100.0,
) -> float:
    """
    Compute layout shift score between two snapshots.

    Measures average position shift of matched elements.

    Args:
        gold_snapshot: Gold DOMSnapshot result
        current_snapshot: Current DOMSnapshot result
        max_shift: Maximum shift in pixels for 0 reward

    Returns:
        Score from 0.0 to 1.0 (1.0 = no shift)
    """
    try:
        gold_nodes = extract_layout_nodes(gold_snapshot)
        current_nodes = extract_layout_nodes(current_snapshot)

        if not gold_nodes:
            return 1.0

        total_shift = 0.0
        matched_count = 0

        for gold in gold_nodes:
            gold_bounds = gold["bounds"]
            if gold_bounds.area() < 1:
                continue

            # Find best matching node (highest IoU)
            best_iou = 0.0
            best_current = None

            for current in current_nodes:
                current_bounds = current["bounds"]
                iou = gold_bounds.iou(current_bounds)
                if iou > best_iou:
                    best_iou = iou
                    best_current = current_bounds

            if best_current and best_iou > 0.3:
                shift = gold_bounds.distance_to(best_current)
                total_shift += shift
                matched_count += 1

        if matched_count == 0:
            return 0.0

        avg_shift = total_shift / matched_count
        # Convert shift to reward (0 shift = 1.0, max_shift = 0.0)
        reward = max(0.0, 1.0 - (avg_shift / max_shift))
        return reward

    except Exception as e:
        logger.error(f"Error computing layout shift score: {e}")
        return 0.0


@dataclass
class LayoutReward:
    """Layout comparison reward breakdown."""
    iou_similarity: float   # IoU-based element matching
    shift_score: float      # Position shift penalty
    total: float            # Combined score


def compute_layout_reward(
    gold_snapshot: Dict[str, Any],
    current_snapshot: Dict[str, Any],
    iou_weight: float = 0.6,
    shift_weight: float = 0.4,
) -> LayoutReward:
    """
    Compute combined layout reward.

    Args:
        gold_snapshot: Gold DOMSnapshot result
        current_snapshot: Current DOMSnapshot result
        iou_weight: Weight for IoU similarity
        shift_weight: Weight for shift score

    Returns:
        LayoutReward with breakdown
    """
    iou_sim = compute_layout_similarity(gold_snapshot, current_snapshot)
    shift_score = compute_layout_shift_score(gold_snapshot, current_snapshot)

    total = iou_weight * iou_sim + shift_weight * shift_score

    return LayoutReward(
        iou_similarity=iou_sim,
        shift_score=shift_score,
        total=total,
    )


async def capture_dom_snapshot(cdp_client) -> Optional[Dict[str, Any]]:
    """
    Capture DOM snapshot via CDP.

    Args:
        cdp_client: CDPClient instance

    Returns:
        DOMSnapshot.captureSnapshot result or None on error
    """
    try:
        result = await cdp_client.send("DOMSnapshot.captureSnapshot", {
            "computedStyles": ["display", "visibility", "opacity", "position"],
            "includePaintOrder": True,
            "includeDOMRects": True,
        })
        return result
    except Exception as e:
        logger.error(f"Error capturing DOM snapshot: {e}")
        return None
