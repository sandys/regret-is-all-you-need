"""
Enhanced semantic reward computation based on accessibility tree analysis.

Goes beyond simple Jaccard similarity to provide multi-dimensional semantic
comparison between gold (fixed) and current (buggy) page states.

Based on research from WebArena, BrowserGym, and browser instrumentation
best practices that show accessibility trees are more robust for RL than
raw DOM or screenshots alone.

Key insight: Accessibility tree provides SEMANTIC compression of page state
that handles dynamic content better than raw HTML.

Signals computed:
1. Role Distribution - Are the same types of elements present?
2. Text Content - Is the semantic text content similar?
3. Interactive Elements - Are buttons/inputs/links in correct states?
4. Landmark Coverage - Are semantic regions (nav, main, etc.) present?
5. Hierarchical Paths - Are parent-child relationships preserved?
6. Form State - Are form elements in expected states?
"""

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# Semantic role categories based on WAI-ARIA specification
INTERACTIVE_ROLES = frozenset({
    "button", "link", "textbox", "checkbox", "radio", "combobox",
    "slider", "spinbutton", "switch", "menuitem", "menuitemcheckbox",
    "menuitemradio", "option", "tab", "treeitem", "searchbox",
    "listbox", "grid", "treegrid",
})

LANDMARK_ROLES = frozenset({
    "banner", "navigation", "main", "complementary", "contentinfo",
    "form", "search", "region", "application",
})

STRUCTURAL_ROLES = frozenset({
    "heading", "list", "listitem", "table", "row", "cell", "rowheader",
    "columnheader", "article", "section", "figure", "img", "separator",
    "menu", "menubar", "toolbar", "tablist", "tabpanel", "tree",
    "group", "dialog", "alertdialog", "alert", "status", "log",
    "marquee", "timer", "tooltip", "progressbar", "meter",
})

# Roles that typically contain important text content
TEXT_BEARING_ROLES = frozenset({
    "heading", "button", "link", "label", "text", "paragraph",
    "listitem", "cell", "menuitem", "option", "tab", "alert",
    "status", "tooltip", "legend", "caption",
})

# State properties that matter for interactive elements
INTERACTIVE_STATES = frozenset({
    "checked", "disabled", "expanded", "pressed", "selected",
    "required", "invalid", "readonly", "busy", "grabbed",
})


@dataclass
class SemanticSignals:
    """
    Extracted semantic signals from an accessibility tree.

    These signals capture the semantic meaning of the page rather than
    its visual appearance or raw DOM structure.
    """
    # Role distribution
    role_counts: Counter = field(default_factory=Counter)

    # Text content by role (role -> list of text)
    text_by_role: Dict[str, List[str]] = field(default_factory=dict)

    # All text content concatenated
    all_text: str = ""

    # Interactive elements: (role, name, states_tuple)
    interactive_elements: Set[Tuple[str, str, Tuple]] = field(default_factory=set)

    # Landmarks present
    landmarks: Set[str] = field(default_factory=set)

    # Hierarchical paths (parent_role -> child_role)
    parent_child_pairs: Set[Tuple[str, str]] = field(default_factory=set)

    # Form element states: (role, name) -> state_dict
    form_states: Dict[Tuple[str, str], Dict[str, bool]] = field(default_factory=dict)

    # Heading structure (level -> list of heading texts)
    headings: Dict[int, List[str]] = field(default_factory=dict)

    # Error/validation states
    error_elements: List[str] = field(default_factory=list)

    # Total node count
    node_count: int = 0

    # Tree depth
    max_depth: int = 0


@dataclass
class SemanticReward:
    """
    Multi-dimensional semantic reward breakdown.

    All scores normalized to 0.0-1.0 range.
    """
    # Individual signal scores
    role_distribution: float = 0.0      # Role type similarity
    text_content: float = 0.0           # Text content similarity
    interactive_elements: float = 0.0   # Interactive element matching
    landmark_coverage: float = 0.0      # Landmark presence matching
    hierarchical_structure: float = 0.0 # Parent-child relationship similarity
    form_state: float = 0.0             # Form element state similarity
    heading_structure: float = 0.0      # Heading hierarchy similarity

    # Metadata
    gold_node_count: int = 0
    current_node_count: int = 0
    issues: List[str] = field(default_factory=list)

    # Configurable weights
    _weights: Dict[str, float] = field(default_factory=lambda: {
        "role_distribution": 0.20,       # Most important: same elements present
        "text_content": 0.20,            # Semantic text matching
        "interactive_elements": 0.20,    # Interactive element states
        "landmark_coverage": 0.10,       # Semantic regions
        "hierarchical_structure": 0.15,  # Tree structure preservation
        "form_state": 0.10,              # Form correctness
        "heading_structure": 0.05,       # Document outline
    })

    @property
    def total(self) -> float:
        """Compute weighted total semantic reward."""
        return (
            self._weights["role_distribution"] * self.role_distribution +
            self._weights["text_content"] * self.text_content +
            self._weights["interactive_elements"] * self.interactive_elements +
            self._weights["landmark_coverage"] * self.landmark_coverage +
            self._weights["hierarchical_structure"] * self.hierarchical_structure +
            self._weights["form_state"] * self.form_state +
            self._weights["heading_structure"] * self.heading_structure
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging/serialization."""
        return {
            "role_distribution": self.role_distribution,
            "text_content": self.text_content,
            "interactive_elements": self.interactive_elements,
            "landmark_coverage": self.landmark_coverage,
            "hierarchical_structure": self.hierarchical_structure,
            "form_state": self.form_state,
            "heading_structure": self.heading_structure,
            "total": self.total,
            "gold_node_count": self.gold_node_count,
            "current_node_count": self.current_node_count,
            "issues": self.issues,
        }


def extract_semantic_signals(ax_nodes: List[Dict[str, Any]]) -> SemanticSignals:
    """
    Extract multi-dimensional semantic signals from accessibility tree.

    Args:
        ax_nodes: List of AXNode objects from CDP Accessibility.getFullAXTree

    Returns:
        SemanticSignals containing all extracted semantic information
    """
    signals = SemanticSignals()

    if not ax_nodes:
        return signals

    # Build node lookup for parent-child relationships
    node_by_id = {}
    for node in ax_nodes:
        node_id = node.get("nodeId")
        if node_id:
            node_by_id[node_id] = node

    all_text_parts = []

    for node in ax_nodes:
        # Skip ignored nodes
        if node.get("ignored", False):
            continue

        # Extract role
        role = node.get("role", {}).get("value", "")
        if not role or role == "none":
            continue

        signals.node_count += 1
        signals.role_counts[role] += 1

        # Extract name (accessible name)
        name = node.get("name", {}).get("value", "")

        # Extract description
        description = node.get("description", {}).get("value", "")

        # Extract properties as dict
        properties = {}
        for prop in node.get("properties", []):
            prop_name = prop.get("name", "")
            prop_value = prop.get("value", {}).get("value")
            if prop_name:
                properties[prop_name] = prop_value

        # Track text content
        if name and role in TEXT_BEARING_ROLES:
            if role not in signals.text_by_role:
                signals.text_by_role[role] = []
            signals.text_by_role[role].append(name)
            all_text_parts.append(name)

        # Track interactive elements with their states
        if role in INTERACTIVE_ROLES:
            # Extract relevant states
            states = tuple(sorted(
                (k, v) for k, v in properties.items()
                if k in INTERACTIVE_STATES and v is not None
            ))
            # Use truncated name for matching (handles dynamic content)
            name_key = name[:100] if name else ""
            signals.interactive_elements.add((role, name_key, states))

            # Track form states separately for detailed comparison
            if role in {"textbox", "checkbox", "radio", "combobox", "slider", "spinbutton", "switch"}:
                form_key = (role, name_key)
                signals.form_states[form_key] = {
                    k: bool(v) for k, v in properties.items()
                    if k in INTERACTIVE_STATES
                }

        # Track landmarks
        if role in LANDMARK_ROLES:
            signals.landmarks.add(role)

        # Track headings by level
        if role == "heading":
            level = properties.get("level", 0)
            if isinstance(level, int) and 1 <= level <= 6:
                if level not in signals.headings:
                    signals.headings[level] = []
                if name:
                    signals.headings[level].append(name)

        # Track error states
        if properties.get("invalid"):
            signals.error_elements.append(f"{role}:{name[:30]}")

        # Track parent-child relationships
        parent_id = node.get("parentId")
        if parent_id and parent_id in node_by_id:
            parent_node = node_by_id[parent_id]
            parent_role = parent_node.get("role", {}).get("value", "")
            if parent_role and parent_role != "none":
                signals.parent_child_pairs.add((parent_role, role))

        # Track depth (approximate from node properties if available)
        # This is a simplification - full depth requires tree traversal
        child_ids = node.get("childIds", [])
        if child_ids:
            signals.max_depth = max(signals.max_depth, len(child_ids))

    signals.all_text = " ".join(all_text_parts)

    return signals


def compute_role_distribution_similarity(
    gold: SemanticSignals,
    current: SemanticSignals,
) -> Tuple[float, List[str]]:
    """
    Compare role distributions between gold and current trees.

    Uses a combination of:
    1. Role set Jaccard similarity (are same roles present?)
    2. Role count correlation (are counts similar?)

    Returns:
        (similarity_score, list_of_issues)
    """
    issues = []

    gold_roles = set(gold.role_counts.keys())
    current_roles = set(current.role_counts.keys())

    if not gold_roles and not current_roles:
        return 1.0, []
    if not gold_roles or not current_roles:
        return 0.0, ["No roles to compare"]

    # Role set Jaccard
    intersection = gold_roles & current_roles
    union = gold_roles | current_roles
    jaccard = len(intersection) / len(union) if union else 0.0

    # Role count similarity (per role)
    count_similarities = []
    for role in union:
        g_count = gold.role_counts.get(role, 0)
        c_count = current.role_counts.get(role, 0)
        if max(g_count, c_count) > 0:
            sim = min(g_count, c_count) / max(g_count, c_count)
            count_similarities.append(sim)

    count_sim = sum(count_similarities) / len(count_similarities) if count_similarities else 0.0

    # Combined score
    score = 0.5 * jaccard + 0.5 * count_sim

    # Track significant missing/extra roles
    missing = gold_roles - current_roles
    extra = current_roles - gold_roles

    if missing:
        important_missing = missing & (INTERACTIVE_ROLES | LANDMARK_ROLES)
        if important_missing:
            issues.append(f"Missing important roles: {', '.join(list(important_missing)[:5])}")

    if extra:
        important_extra = extra & (INTERACTIVE_ROLES | LANDMARK_ROLES)
        if important_extra:
            issues.append(f"Extra roles not in gold: {', '.join(list(important_extra)[:5])}")

    return score, issues


def compute_text_content_similarity(
    gold: SemanticSignals,
    current: SemanticSignals,
) -> Tuple[float, List[str]]:
    """
    Compare text content using token-based similarity.

    Uses word overlap (Jaccard on tokens) which is more robust to
    minor text variations than exact string matching.
    """
    issues = []

    # Tokenize (simple whitespace split, lowercase)
    gold_tokens = set(gold.all_text.lower().split())
    current_tokens = set(current.all_text.lower().split())

    # Filter out very short tokens (noise)
    gold_tokens = {t for t in gold_tokens if len(t) > 2}
    current_tokens = {t for t in current_tokens if len(t) > 2}

    if not gold_tokens and not current_tokens:
        return 1.0, []
    if not gold_tokens or not current_tokens:
        return 0.0, ["Text content missing"]

    # Jaccard on tokens
    intersection = gold_tokens & current_tokens
    union = gold_tokens | current_tokens
    jaccard = len(intersection) / len(union) if union else 0.0

    # Check for significantly different content
    missing_ratio = len(gold_tokens - current_tokens) / len(gold_tokens) if gold_tokens else 0
    if missing_ratio > 0.3:
        issues.append(f"Missing ~{int(missing_ratio*100)}% of gold text content")

    return jaccard, issues


def compute_interactive_element_similarity(
    gold: SemanticSignals,
    current: SemanticSignals,
) -> Tuple[float, List[str]]:
    """
    Compare interactive elements (buttons, inputs, links) with their states.

    This is critical for visual bug fixing - wrong button states or missing
    interactive elements are clear bugs.
    """
    issues = []

    gold_elements = gold.interactive_elements
    current_elements = current.interactive_elements

    if not gold_elements and not current_elements:
        return 1.0, []
    if not gold_elements:
        return 0.5, ["Gold has no interactive elements"]

    # Match by (role, name) ignoring states first
    gold_by_id = {(role, name): states for role, name, states in gold_elements}
    current_by_id = {(role, name): states for role, name, states in current_elements}

    gold_ids = set(gold_by_id.keys())
    current_ids = set(current_by_id.keys())

    # Presence matching
    matched_ids = gold_ids & current_ids
    presence_score = len(matched_ids) / len(gold_ids) if gold_ids else 0.0

    # State matching (for elements that exist in both)
    state_matches = 0
    state_total = 0
    for elem_id in matched_ids:
        gold_states = gold_by_id[elem_id]
        current_states = current_by_id[elem_id]
        if gold_states == current_states:
            state_matches += 1
        state_total += 1

    state_score = state_matches / state_total if state_total > 0 else 1.0

    # Combined score (presence matters more than state)
    score = 0.7 * presence_score + 0.3 * state_score

    # Track issues
    missing = gold_ids - current_ids
    if missing:
        missing_list = [f"{role}:{name[:20]}" for role, name in list(missing)[:3]]
        issues.append(f"Missing interactive elements: {', '.join(missing_list)}")

    state_mismatches = state_total - state_matches
    if state_mismatches > 0:
        issues.append(f"{state_mismatches} interactive elements have wrong states")

    return score, issues


def compute_landmark_coverage(
    gold: SemanticSignals,
    current: SemanticSignals,
) -> Tuple[float, List[str]]:
    """
    Compare presence of semantic landmarks.

    Landmarks (nav, main, banner, etc.) are critical for page structure
    and accessibility.
    """
    issues = []

    gold_landmarks = gold.landmarks
    current_landmarks = current.landmarks

    if not gold_landmarks and not current_landmarks:
        return 1.0, []
    if not gold_landmarks:
        return 0.5 if current_landmarks else 1.0, []

    # Coverage: what fraction of gold landmarks are in current?
    covered = gold_landmarks & current_landmarks
    coverage = len(covered) / len(gold_landmarks)

    missing = gold_landmarks - current_landmarks
    if missing:
        issues.append(f"Missing landmarks: {', '.join(missing)}")

    return coverage, issues


def compute_hierarchical_similarity(
    gold: SemanticSignals,
    current: SemanticSignals,
) -> Tuple[float, List[str]]:
    """
    Compare parent-child relationships in the tree structure.

    This captures structural relationships beyond simple role presence.
    """
    issues = []

    gold_pairs = gold.parent_child_pairs
    current_pairs = current.parent_child_pairs

    if not gold_pairs and not current_pairs:
        return 1.0, []
    if not gold_pairs or not current_pairs:
        return 0.0, ["No hierarchical structure to compare"]

    # Jaccard on parent-child pairs
    intersection = gold_pairs & current_pairs
    union = gold_pairs | current_pairs
    jaccard = len(intersection) / len(union) if union else 0.0

    # Track significant structural differences
    missing_pairs = len(gold_pairs - current_pairs)
    if missing_pairs > len(gold_pairs) * 0.2:
        issues.append(f"~{missing_pairs} parent-child relationships missing")

    return jaccard, issues


def compute_form_state_similarity(
    gold: SemanticSignals,
    current: SemanticSignals,
) -> Tuple[float, List[str]]:
    """
    Compare form element states in detail.

    For form-heavy pages, this provides fine-grained state comparison.
    """
    issues = []

    gold_forms = gold.form_states
    current_forms = current.form_states

    if not gold_forms and not current_forms:
        return 1.0, []
    if not gold_forms:
        return 0.5 if current_forms else 1.0, []

    # Match by form element identifier
    matched_score = 0.0
    total = 0

    for form_id, gold_states in gold_forms.items():
        current_states = current_forms.get(form_id, {})
        if current_states:
            # Compare states
            matching_states = sum(
                1 for k, v in gold_states.items()
                if current_states.get(k) == v
            )
            total_states = max(len(gold_states), len(current_states))
            if total_states > 0:
                matched_score += matching_states / total_states
            else:
                matched_score += 1.0
        total += 1

    score = matched_score / total if total > 0 else 1.0

    # Missing form elements
    missing = set(gold_forms.keys()) - set(current_forms.keys())
    if missing:
        issues.append(f"{len(missing)} form elements missing")

    return score, issues


def compute_heading_structure_similarity(
    gold: SemanticSignals,
    current: SemanticSignals,
) -> Tuple[float, List[str]]:
    """
    Compare heading structure (h1-h6 hierarchy).

    Heading structure is important for document outline and accessibility.
    """
    issues = []

    gold_headings = gold.headings
    current_headings = current.headings

    if not gold_headings and not current_headings:
        return 1.0, []
    if not gold_headings:
        return 0.5, []

    # Compare heading levels present
    gold_levels = set(gold_headings.keys())
    current_levels = set(current_headings.keys())

    level_score = len(gold_levels & current_levels) / len(gold_levels) if gold_levels else 1.0

    # Compare heading counts per level
    count_scores = []
    for level in gold_levels | current_levels:
        g_count = len(gold_headings.get(level, []))
        c_count = len(current_headings.get(level, []))
        if max(g_count, c_count) > 0:
            count_scores.append(min(g_count, c_count) / max(g_count, c_count))

    count_score = sum(count_scores) / len(count_scores) if count_scores else 1.0

    score = 0.5 * level_score + 0.5 * count_score

    missing_levels = gold_levels - current_levels
    if missing_levels:
        issues.append(f"Missing heading levels: h{', h'.join(str(l) for l in missing_levels)}")

    return score, issues


class SemanticRewardError(Exception):
    """Raised when semantic reward computation fails."""
    pass


def compute_semantic_reward(
    gold_nodes: List[Dict[str, Any]],
    current_nodes: List[Dict[str, Any]],
    weights: Optional[Dict[str, float]] = None,
    strict: bool = True,
) -> SemanticReward:
    """
    Compute comprehensive semantic reward comparing gold and current accessibility trees.

    This is the main entry point for semantic reward computation.

    Args:
        gold_nodes: Accessibility tree nodes from gold (fixed) version
        current_nodes: Accessibility tree nodes from current (buggy) version
        weights: Optional custom weights for signal combination
        strict: If True, raise exception on error instead of returning empty reward

    Returns:
        SemanticReward with multi-dimensional breakdown

    Raises:
        SemanticRewardError: If computation fails and strict=True
    """
    reward = SemanticReward()
    all_issues = []

    # Validate inputs
    if gold_nodes is None:
        msg = "Gold accessibility tree is None - cannot compute semantic reward"
        logger.error(f"[Semantic Reward] ERROR: {msg}")
        if strict:
            raise SemanticRewardError(msg)
        reward.issues = [msg]
        return reward

    if current_nodes is None:
        msg = "Current accessibility tree is None - cannot compute semantic reward"
        logger.error(f"[Semantic Reward] ERROR: {msg}")
        if strict:
            raise SemanticRewardError(msg)
        reward.issues = [msg]
        return reward

    logger.info(f"[Semantic Reward] Computing from {len(gold_nodes)} gold nodes, {len(current_nodes)} current nodes")

    try:
        # Extract signals from both trees
        gold_signals = extract_semantic_signals(gold_nodes)
        current_signals = extract_semantic_signals(current_nodes)

        reward.gold_node_count = gold_signals.node_count
        reward.current_node_count = current_signals.node_count

        logger.info(
            f"[Semantic Reward] Extracted signals: "
            f"gold={gold_signals.node_count} nodes, {len(gold_signals.role_counts)} roles, "
            f"current={current_signals.node_count} nodes, {len(current_signals.role_counts)} roles"
        )

        # Compute each dimension
        role_score, role_issues = compute_role_distribution_similarity(
            gold_signals, current_signals
        )
        reward.role_distribution = role_score
        all_issues.extend(role_issues)
        logger.info(f"[Semantic Reward] Role distribution: {role_score:.4f}")

        text_score, text_issues = compute_text_content_similarity(
            gold_signals, current_signals
        )
        reward.text_content = text_score
        all_issues.extend(text_issues)
        logger.info(f"[Semantic Reward] Text content: {text_score:.4f}")

        interactive_score, interactive_issues = compute_interactive_element_similarity(
            gold_signals, current_signals
        )
        reward.interactive_elements = interactive_score
        all_issues.extend(interactive_issues)
        logger.info(f"[Semantic Reward] Interactive elements: {interactive_score:.4f}")

        landmark_score, landmark_issues = compute_landmark_coverage(
            gold_signals, current_signals
        )
        reward.landmark_coverage = landmark_score
        all_issues.extend(landmark_issues)
        logger.info(f"[Semantic Reward] Landmark coverage: {landmark_score:.4f}")

        hierarchical_score, hierarchical_issues = compute_hierarchical_similarity(
            gold_signals, current_signals
        )
        reward.hierarchical_structure = hierarchical_score
        all_issues.extend(hierarchical_issues)
        logger.info(f"[Semantic Reward] Hierarchical structure: {hierarchical_score:.4f}")

        form_score, form_issues = compute_form_state_similarity(
            gold_signals, current_signals
        )
        reward.form_state = form_score
        all_issues.extend(form_issues)
        logger.info(f"[Semantic Reward] Form state: {form_score:.4f}")

        heading_score, heading_issues = compute_heading_structure_similarity(
            gold_signals, current_signals
        )
        reward.heading_structure = heading_score
        all_issues.extend(heading_issues)
        logger.info(f"[Semantic Reward] Heading structure: {heading_score:.4f}")

        reward.issues = all_issues[:10]  # Limit to top 10 issues

        if weights:
            reward._weights.update(weights)

        logger.info(f"[Semantic Reward] Total weighted score: {reward.total:.4f}")

    except Exception as e:
        msg = f"Error computing semantic reward: {e}"
        logger.error(f"[Semantic Reward] ERROR: {msg}")
        if strict:
            raise SemanticRewardError(msg) from e
        reward.issues = [f"Computation error: {str(e)[:100]}"]

    return reward


async def capture_accessibility_tree(
    cdp_client,
    session_id: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Capture accessibility tree via CDP.

    Args:
        cdp_client: CDPClient instance

    Returns:
        List of AXNode objects or None on error
    """
    try:
        result = await cdp_client.send(
            "Accessibility.getFullAXTree",
            {},
            session_id=session_id,
        )
        return result.get("nodes", [])
    except Exception as e:
        logger.error(f"Error capturing accessibility tree: {e}")
        return None


# Convenience function for backward compatibility with existing code
def compute_accessibility_similarity_enhanced(
    gold_tree: List[Dict[str, Any]],
    current_tree: List[Dict[str, Any]],
) -> float:
    """
    Enhanced accessibility similarity using multi-signal approach.

    Drop-in replacement for the simple Jaccard-based similarity.

    Returns:
        Combined similarity score from 0.0 to 1.0
    """
    reward = compute_semantic_reward(gold_tree, current_tree)
    return reward.total
