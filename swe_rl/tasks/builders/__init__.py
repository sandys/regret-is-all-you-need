"""
Task Builders Package.

Builders handle the Build phase of the Build/Execute separation.
Each builder creates self-contained task directories from different sources:

- SWEBenchBuilder: SWE-bench datasets (Verified, Multimodal)
- GitHubBuilder: Arbitrary GitHub repositories
- CustomBuilder: User-provided Dockerfiles

After building, use TaskExecutor to run tasks.
"""

from .base import TaskBuilder
from .swebench import SWEBenchBuilder
from .github import GitHubBuilder, build_from_github
from .custom import CustomBuilder, build_custom_task

__all__ = [
    "TaskBuilder",
    "SWEBenchBuilder",
    "GitHubBuilder",
    "build_from_github",
    "CustomBuilder",
    "build_custom_task",
]
