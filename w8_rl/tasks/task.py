"""
Task dataclass for SWE-bench tasks.

Supports both:
- SWE-bench Multimodal (JavaScript frontend tasks)
- SWE-bench Verified (Python tasks)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class Task:
    """
    Represents a single SWE-bench task.

    A task contains all information needed to set up and evaluate
    a code-fixing challenge with visual verification.

    Supports both JavaScript (Multimodal) and Python (Verified) tasks.
    """

    # Core identifiers
    instance_id: str  # e.g., "chartjs__Chart.js-8650" or "django__django-12345"
    repo: str  # e.g., "chartjs/Chart.js" or "django/django"

    # Git information
    base_commit: str  # Buggy commit (start state)
    patch: str  # Fix patch to apply for gold state

    # Problem description
    problem_statement: str  # GitHub issue text

    # Testing
    test_patch: Optional[str] = None  # Patch for tests
    test_cmd: str = "npm test"  # Command to run tests
    test_timeout: int = 300  # Test timeout in seconds

    # Visual testing
    visual_test_url: Optional[str] = None  # URL to navigate for visual test
    gold_screenshot: Optional[str] = None  # Base64-encoded gold screenshot

    # Build configuration (JavaScript)
    install_cmd: str = "npm install"  # Install dependencies
    build_cmd: Optional[str] = "npm run build"  # Build command
    serve_cmd: Optional[str] = "npm run dev"  # Serve command for visual testing
    serve_port: Optional[int] = 3000  # Port the dev server runs on

    # JavaScript-specific
    node_version: str = "18"  # Required Node.js version

    # Python-specific (SWE-bench Verified)
    python_version: Optional[str] = None  # e.g., "3.11"
    environment_setup_commit: Optional[str] = None  # Commit for env setup
    fail_to_pass: Optional[str] = None  # Tests that should pass after fix
    pass_to_pass: Optional[str] = None  # Tests that should still pass
    ui_type: Optional[str] = None  # "web_framework", "visualization", "documentation"

    # Environment
    environment_vars: dict = field(default_factory=dict)

    # Metadata
    created_at: Optional[str] = None
    difficulty: Optional[str] = None  # easy, medium, hard, or "15 min - 1 hour"
    category: Optional[str] = None  # e.g., "chart", "form", "layout"
    version: Optional[str] = None  # Repository version (e.g., "2.2" for Django)

    # Curation fields (for Problem Design Engineer workflow)
    golden_reasoning_trace: Optional[str] = None  # Human-written Chain of Thought
    curated: bool = False  # Whether task has been curated
    curator: Optional[str] = None  # Who curated (email)
    curated_at: Optional[str] = None  # When curated (ISO timestamp)
    curator_notes: Optional[str] = None  # Notes from curator
    bug_type: Optional[str] = None  # visual, logic, performance, etc.
    fix_complexity: Optional[str] = None  # trivial, moderate, complex

    @property
    def is_python_task(self) -> bool:
        """Check if this is a Python task (Verified) vs JavaScript (Multimodal)."""
        return self.python_version is not None

    @property
    def language(self) -> str:
        """Get the primary language for this task."""
        return "python" if self.is_python_task else "javascript"

    @property
    def short_id(self) -> str:
        """Get a shortened instance ID for display."""
        return self.instance_id.split("__")[-1] if "__" in self.instance_id else self.instance_id

    @property
    def repo_owner(self) -> str:
        """Get the repository owner."""
        return self.repo.split("/")[0] if "/" in self.repo else self.repo

    @property
    def repo_name(self) -> str:
        """Get the repository name."""
        return self.repo.split("/")[-1] if "/" in self.repo else self.repo

    @property
    def github_url(self) -> str:
        """Get the GitHub URL for the repository."""
        return f"https://github.com/{self.repo}"

    @property
    def has_ui_component(self) -> bool:
        """Check if task has a UI component for browser testing."""
        return self.ui_type is not None or self.serve_cmd is not None

    def to_dict(self) -> dict:
        """Convert task to dictionary for serialization."""
        return {
            "instance_id": self.instance_id,
            "repo": self.repo,
            "base_commit": self.base_commit,
            "patch": self.patch,
            "problem_statement": self.problem_statement,
            "test_patch": self.test_patch,
            "test_cmd": self.test_cmd,
            "visual_test_url": self.visual_test_url,
            "install_cmd": self.install_cmd,
            "build_cmd": self.build_cmd,
            "serve_cmd": self.serve_cmd,
            "serve_port": self.serve_port,
            # JavaScript
            "node_version": self.node_version,
            # Python
            "python_version": self.python_version,
            "environment_setup_commit": self.environment_setup_commit,
            "fail_to_pass": self.fail_to_pass,
            "pass_to_pass": self.pass_to_pass,
            "ui_type": self.ui_type,
            # Metadata
            "difficulty": self.difficulty,
            "version": self.version,
            # Curation fields
            "golden_reasoning_trace": self.golden_reasoning_trace,
            "curated": self.curated,
            "curator": self.curator,
            "curated_at": self.curated_at,
            "curator_notes": self.curator_notes,
            "bug_type": self.bug_type,
            "fix_complexity": self.fix_complexity,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        """Create task from dictionary."""
        return cls(
            instance_id=data["instance_id"],
            repo=data["repo"],
            base_commit=data["base_commit"],
            patch=data["patch"],
            problem_statement=data["problem_statement"],
            test_patch=data.get("test_patch"),
            test_cmd=data.get("test_cmd", "npm test"),
            visual_test_url=data.get("visual_test_url"),
            gold_screenshot=data.get("gold_screenshot"),
            install_cmd=data.get("install_cmd", "npm install"),
            build_cmd=data.get("build_cmd", "npm run build"),
            serve_cmd=data.get("serve_cmd", "npm run dev"),
            serve_port=data.get("serve_port", 3000),
            # JavaScript
            node_version=data.get("node_version", "18"),
            # Python
            python_version=data.get("python_version"),
            environment_setup_commit=data.get("environment_setup_commit"),
            fail_to_pass=data.get("fail_to_pass"),
            pass_to_pass=data.get("pass_to_pass"),
            ui_type=data.get("ui_type"),
            # Environment
            environment_vars=data.get("environment_vars", {}),
            created_at=data.get("created_at"),
            difficulty=data.get("difficulty"),
            category=data.get("category"),
            version=data.get("version"),
            # Curation fields
            golden_reasoning_trace=data.get("golden_reasoning_trace"),
            curated=data.get("curated", False),
            curator=data.get("curator"),
            curated_at=data.get("curated_at"),
            curator_notes=data.get("curator_notes"),
            bug_type=data.get("bug_type"),
            fix_complexity=data.get("fix_complexity"),
        )
