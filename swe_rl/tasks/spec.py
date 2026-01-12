"""
TaskSpec - Runtime model for task execution.

This is the contract between Build and Execute phases.
TaskSpec is loaded from a task directory's metadata.json and contains
everything needed to execute a task without external dependencies.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Any, Dict


class TaskValidationError(Exception):
    """Raised when a task directory is invalid or incomplete."""
    pass


@dataclass
class TaskSpec:
    """
    Runtime task specification loaded from a task directory.

    This is the source-agnostic execution model. The executor only needs
    a TaskSpec to run a task - it doesn't care where the task came from
    (SWE-bench, GitHub, custom, etc.).

    Required fields:
        - instance_id: Unique identifier for the task
        - problem_statement: Description of what to fix (agent prompt)
        - test_cmd: Command to run tests
        - fail_to_pass: Tests that must pass after fix
        - pass_to_pass: Tests that must remain passing
        - task_dir: Path to the task directory

    Optional fields enable enhanced features (visual rewards, patch comparison, etc.)
    """

    # =========================================================================
    # REQUIRED FIELDS - Minimal for execution
    # =========================================================================

    instance_id: str
    problem_statement: str
    test_cmd: str
    fail_to_pass: List[str]
    pass_to_pass: List[str]
    task_dir: Path

    # =========================================================================
    # OPTIONAL FIELDS - Enhanced features
    # =========================================================================

    # Repository info (for traceability)
    repo: Optional[str] = None
    base_commit: Optional[str] = None

    # Gold patch (for patch similarity reward)
    patch: Optional[str] = None

    # Visual rewards (requires dev server)
    serve_cmd: Optional[str] = None
    serve_port: Optional[int] = None
    visual_test_url: Optional[str] = None

    # Build hints (used by builders, optional at execution)
    install_cmd: Optional[str] = None
    build_cmd: Optional[str] = None
    python_version: Optional[str] = None
    node_version: Optional[str] = None

    # Metadata
    ui_type: Optional[str] = None  # web_framework, visualization, documentation
    difficulty: Optional[str] = None
    version: Optional[str] = None

    # Curation (human annotations)
    curated: bool = False
    curator: Optional[str] = None
    curator_notes: Optional[str] = None
    bug_type: Optional[str] = None
    fix_complexity: Optional[str] = None
    golden_reasoning_trace: Optional[str] = None

    # Design2Code specific (for screenshot-to-code tasks)
    task_type: Optional[str] = None  # "design2code" or None for SWE-bench
    reference_image_path: Optional[str] = None
    reference_html_path: Optional[str] = None  # Path to reference HTML file
    category: Optional[str] = None

    # =========================================================================
    # PROPERTIES
    # =========================================================================

    @property
    def dockerfile_path(self) -> Path:
        """Path to the main Dockerfile (buggy state)."""
        return self.task_dir / "Dockerfile"

    @property
    def gold_dockerfile_path(self) -> Optional[Path]:
        """Path to gold Dockerfile (fixed state), if exists."""
        path = self.task_dir / "Dockerfile.gold"
        return path if path.exists() else None

    @property
    def fix_patch_path(self) -> Optional[Path]:
        """Path to gold fix patch, if exists."""
        path = self.task_dir / "patches" / "fix.patch"
        return path if path.exists() else None

    @property
    def test_patch_path(self) -> Optional[Path]:
        """Path to test patch, if exists."""
        path = self.task_dir / "patches" / "test.patch"
        return path if path.exists() else None

    @property
    def metadata_path(self) -> Path:
        """Path to metadata.json."""
        return self.task_dir / "metadata.json"

    @property
    def has_visual_component(self) -> bool:
        """Whether this task has a visual component (dev server)."""
        return self.serve_cmd is not None and self.serve_port is not None

    @property
    def has_gold_patch(self) -> bool:
        """Whether a gold patch is available for comparison."""
        return self.patch is not None or (self.fix_patch_path is not None and self.fix_patch_path.exists())

    @property
    def is_design2code(self) -> bool:
        """Whether this is a Design2Code task (screenshot-to-code)."""
        return (
            self.task_type == "design2code"
            or self.instance_id.startswith("design2code_")
        )

    @property
    def is_canary(self) -> bool:
        """Whether this is a canary validation task."""
        return (
            self.task_type == "canary"
            or self.instance_id.startswith("canary_")
        )

    @property
    def reference_image(self) -> Optional[Path]:
        """Path to reference image for Design2Code tasks."""
        if self.reference_image_path:
            return Path(self.reference_image_path)
        # Try default location
        ref_path = self.task_dir / "reference.png"
        return ref_path if ref_path.exists() else None

    @property
    def image_name(self) -> str:
        """Docker image name for this task."""
        # Normalize instance_id for Docker image naming
        normalized = self.instance_id.lower().replace("__", "-").replace("/", "-")
        return f"swe-rl/{normalized}:latest"

    @property
    def gold_image_name(self) -> str:
        """Docker image name for gold (fixed) version."""
        normalized = self.instance_id.lower().replace("__", "-").replace("/", "-")
        return f"swe-rl/{normalized}:gold"

    # =========================================================================
    # VALIDATION
    # =========================================================================

    def validate(self) -> List[str]:
        """
        Validate the task specification.

        Returns:
            List of validation issues (empty if valid)
        """
        issues = []

        # Required fields
        if not self.instance_id:
            issues.append("Missing required field: instance_id")
        if not self.problem_statement:
            issues.append("Missing required field: problem_statement")
        # test_cmd is required for SWE-bench but not for Design2Code or canary tasks
        if not self.is_design2code and not self.is_canary and not self.test_cmd:
            issues.append("Missing required field: test_cmd")

        # Task directory checks
        if not self.task_dir.exists():
            issues.append(f"Task directory does not exist: {self.task_dir}")
        elif not self.dockerfile_path.exists():
            issues.append(f"Dockerfile not found: {self.dockerfile_path}")

        # Test list validation (skip for Design2Code and canary tasks)
        if not self.is_design2code and not self.is_canary:
            if not self.fail_to_pass and not self.pass_to_pass:
                issues.append("No tests defined (both fail_to_pass and pass_to_pass are empty)")

        # Design2Code specific validation
        if self.is_design2code:
            if not self.reference_image or not self.reference_image.exists():
                issues.append("Design2Code task missing reference image")

        return issues

    def is_valid(self) -> bool:
        """Check if task is valid for execution."""
        return len(self.validate()) == 0

    # =========================================================================
    # SERIALIZATION
    # =========================================================================

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for metadata.json."""
        return {
            "instance_id": self.instance_id,
            "problem_statement": self.problem_statement,
            "test_cmd": self.test_cmd,
            "fail_to_pass": json.dumps(self.fail_to_pass),
            "pass_to_pass": json.dumps(self.pass_to_pass),
            "repo": self.repo,
            "base_commit": self.base_commit,
            "patch": self.patch,
            "serve_cmd": self.serve_cmd,
            "serve_port": self.serve_port,
            "visual_test_url": self.visual_test_url,
            "install_cmd": self.install_cmd,
            "build_cmd": self.build_cmd,
            "python_version": self.python_version,
            "node_version": self.node_version,
            "ui_type": self.ui_type,
            "difficulty": self.difficulty,
            "version": self.version,
            "curated": self.curated,
            "curator": self.curator,
            "curator_notes": self.curator_notes,
            "bug_type": self.bug_type,
            "fix_complexity": self.fix_complexity,
            "golden_reasoning_trace": self.golden_reasoning_trace,
            # Design2Code
            "task_type": self.task_type,
            "reference_image_path": self.reference_image_path,
            "reference_html_path": self.reference_html_path,
            "category": self.category,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], task_dir: Path) -> "TaskSpec":
        """
        Create TaskSpec from a dictionary (e.g., loaded from metadata.json).

        Handles both uppercase (SWE-bench) and lowercase field names.
        Handles test lists as both JSON strings and Python lists.
        """
        # Parse test lists (handle string or list format)
        fail_to_pass = cls._parse_test_list(
            data.get("fail_to_pass") or data.get("FAIL_TO_PASS", "[]")
        )
        pass_to_pass = cls._parse_test_list(
            data.get("pass_to_pass") or data.get("PASS_TO_PASS", "[]")
        )

        return cls(
            # Required
            instance_id=data.get("instance_id", ""),
            problem_statement=data.get("problem_statement", ""),
            test_cmd=data.get("test_cmd", "pytest"),
            fail_to_pass=fail_to_pass,
            pass_to_pass=pass_to_pass,
            task_dir=task_dir,

            # Optional - repository
            repo=data.get("repo"),
            base_commit=data.get("base_commit"),

            # Optional - patch
            patch=data.get("patch"),

            # Optional - visual
            serve_cmd=data.get("serve_cmd"),
            serve_port=data.get("serve_port"),
            visual_test_url=data.get("visual_test_url"),

            # Optional - build
            install_cmd=data.get("install_cmd"),
            build_cmd=data.get("build_cmd"),
            python_version=data.get("python_version"),
            node_version=data.get("node_version"),

            # Optional - metadata
            ui_type=data.get("ui_type"),
            difficulty=data.get("difficulty"),
            version=data.get("version"),

            # Optional - curation
            curated=data.get("curated", False),
            curator=data.get("curator"),
            curator_notes=data.get("curator_notes"),
            bug_type=data.get("bug_type"),
            fix_complexity=data.get("fix_complexity"),
            golden_reasoning_trace=data.get("golden_reasoning_trace"),

            # Optional - Design2Code
            task_type=data.get("task_type"),
            reference_image_path=data.get("reference_image_path"),
            reference_html_path=data.get("reference_html_path"),
            category=data.get("category"),
        )

    @classmethod
    def from_metadata(cls, task_dir: Path) -> "TaskSpec":
        """
        Load TaskSpec from a task directory's metadata.json.

        Args:
            task_dir: Path to task directory containing metadata.json

        Returns:
            TaskSpec instance

        Raises:
            TaskValidationError: If metadata.json is missing or invalid
        """
        task_dir = Path(task_dir)
        metadata_path = task_dir / "metadata.json"

        if not metadata_path.exists():
            raise TaskValidationError(f"metadata.json not found in {task_dir}")

        try:
            with open(metadata_path) as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise TaskValidationError(f"Invalid JSON in {metadata_path}: {e}")

        return cls.from_dict(data, task_dir)

    @staticmethod
    def _parse_test_list(value: Any) -> List[str]:
        """
        Parse test list from various formats.

        Handles:
        - JSON string: '["test1", "test2"]'
        - Python list: ["test1", "test2"]
        - None/empty: returns []
        """
        if value is None:
            return []

        if isinstance(value, list):
            return value

        if isinstance(value, str):
            if not value or value == "[]":
                return []
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass

        return []

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def get_gold_patch(self) -> Optional[str]:
        """
        Get the gold patch content.

        Returns patch from metadata or reads from patches/fix.patch file.
        """
        if self.patch:
            return self.patch

        if self.fix_patch_path and self.fix_patch_path.exists():
            return self.fix_patch_path.read_text()

        return None

    def get_test_patch(self) -> Optional[str]:
        """Get the test patch content if exists."""
        if self.test_patch_path and self.test_patch_path.exists():
            return self.test_patch_path.read_text()
        return None

    def __repr__(self) -> str:
        return (
            f"TaskSpec(instance_id={self.instance_id!r}, "
            f"tests={len(self.fail_to_pass)}+{len(self.pass_to_pass)}, "
            f"visual={self.has_visual_component})"
        )
