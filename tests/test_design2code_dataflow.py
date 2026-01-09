"""
Tests for Design2Code data flow validation.

These tests ensure that the Design2Code task data flows correctly from:
1. Builder (writes metadata.json)
2. TaskSpec (loads metadata.json)
3. Evaluator (receives instance dict)

Critical field: reference_html_path must flow through without being lost.
"""

import json
import tempfile
from pathlib import Path

import pytest

from swe_rl.tasks.spec import TaskSpec


class TestTaskSpecDesign2CodeFields:
    """Test that TaskSpec correctly handles Design2Code-specific fields."""

    def test_reference_html_path_field_exists(self):
        """TaskSpec must have reference_html_path field (not reference_html)."""
        # Check field exists in dataclass
        assert hasattr(TaskSpec, "__dataclass_fields__")
        fields = TaskSpec.__dataclass_fields__

        # Must have reference_html_path
        assert "reference_html_path" in fields, (
            "TaskSpec missing 'reference_html_path' field. "
            "This breaks Design2Code data flow!"
        )

        # Must NOT have old reference_html field
        assert "reference_html" not in fields, (
            "TaskSpec has deprecated 'reference_html' field. "
            "Should be 'reference_html_path' to match builder output."
        )

    def test_from_dict_loads_reference_html_path(self):
        """TaskSpec.from_dict must load reference_html_path from metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)

            # Simulate what Design2CodeBuilder writes to metadata.json
            metadata = {
                "instance_id": "design2code_0001",
                "problem_statement": "Generate HTML...",
                "test_cmd": "",
                "fail_to_pass": "[]",
                "pass_to_pass": "[]",
                "task_type": "design2code",
                "reference_image_path": "/path/to/reference.png",
                "reference_html_path": "/path/to/reference.html",  # Builder writes this
                "category": "unknown",
            }

            # Create TaskSpec from dict
            spec = TaskSpec.from_dict(metadata, task_dir)

            # Must load reference_html_path correctly
            assert spec.reference_html_path == "/path/to/reference.html", (
                f"TaskSpec.from_dict failed to load reference_html_path. "
                f"Got: {spec.reference_html_path}"
            )

    def test_to_dict_includes_reference_html_path(self):
        """TaskSpec.to_dict must include reference_html_path key."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)

            # Create a Design2Code TaskSpec
            spec = TaskSpec(
                instance_id="design2code_0001",
                problem_statement="Generate HTML...",
                test_cmd="",
                fail_to_pass=[],
                pass_to_pass=[],
                task_dir=task_dir,
                task_type="design2code",
                reference_image_path="/path/to/reference.png",
                reference_html_path="/path/to/reference.html",
            )

            # Convert to dict (this is what CLI passes to evaluator)
            result = spec.to_dict()

            # Must have reference_html_path key
            assert "reference_html_path" in result, (
                "TaskSpec.to_dict missing 'reference_html_path' key. "
                "Evaluator will not receive the reference HTML path!"
            )
            assert result["reference_html_path"] == "/path/to/reference.html"

            # Must NOT have old reference_html key
            assert "reference_html" not in result, (
                "TaskSpec.to_dict has deprecated 'reference_html' key. "
                "Should be 'reference_html_path'."
            )

    def test_roundtrip_preserves_reference_html_path(self):
        """Data must survive: metadata.json -> TaskSpec -> dict -> evaluator."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)

            # Step 1: Simulate builder writing metadata.json
            original_metadata = {
                "instance_id": "design2code_0001",
                "problem_statement": "Generate HTML...",
                "test_cmd": "",
                "fail_to_pass": "[]",
                "pass_to_pass": "[]",
                "task_type": "design2code",
                "reference_image_path": str(task_dir / "reference.png"),
                "reference_html_path": str(task_dir / "reference.html"),
                "category": "unknown",
                "serve_cmd": "python -m http.server 8000",
                "serve_port": 8000,
            }

            metadata_path = task_dir / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(original_metadata, f)

            # Create dummy files
            (task_dir / "reference.png").touch()
            (task_dir / "reference.html").touch()
            (task_dir / "Dockerfile").write_text("FROM python:3.12\n")

            # Step 2: Load via TaskSpec.from_metadata (simulates executor.load_task)
            spec = TaskSpec.from_metadata(task_dir)

            # Step 3: Convert to dict (simulates CLI passing to evaluator)
            instance_dict = spec.to_dict()

            # Step 4: Simulate evaluator reading reference_html_path
            evaluator_receives = instance_dict.get("reference_html_path")

            assert evaluator_receives is not None, (
                "CRITICAL: reference_html_path lost in data flow! "
                "Evaluator will not be able to run official Design2Code evaluation."
            )
            assert evaluator_receives == str(task_dir / "reference.html"), (
                f"reference_html_path corrupted in data flow. "
                f"Expected: {task_dir / 'reference.html'}, Got: {evaluator_receives}"
            )


class TestDesign2CodeTaskDetection:
    """Test that Design2Code tasks are correctly identified."""

    def test_is_design2code_by_task_type(self):
        """Tasks with task_type='design2code' should be detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)

            spec = TaskSpec(
                instance_id="some_random_id",
                problem_statement="...",
                test_cmd="",
                fail_to_pass=[],
                pass_to_pass=[],
                task_dir=task_dir,
                task_type="design2code",
            )

            assert spec.is_design2code is True

    def test_is_design2code_by_instance_id_prefix(self):
        """Tasks with instance_id starting with 'design2code_' should be detected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)

            spec = TaskSpec(
                instance_id="design2code_0001",
                problem_statement="...",
                test_cmd="",
                fail_to_pass=[],
                pass_to_pass=[],
                task_dir=task_dir,
            )

            assert spec.is_design2code is True

    def test_swebench_not_detected_as_design2code(self):
        """SWE-bench tasks should NOT be detected as Design2Code."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)

            spec = TaskSpec(
                instance_id="django__django-10914",
                problem_statement="...",
                test_cmd="pytest",
                fail_to_pass=["test_something"],
                pass_to_pass=[],
                task_dir=task_dir,
            )

            assert spec.is_design2code is False


class TestMetadataJsonCompatibility:
    """Test compatibility with actual metadata.json files from builders."""

    def test_loads_real_design2code_metadata_format(self):
        """Test loading metadata in the exact format Design2CodeBuilder writes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_dir = Path(tmpdir)

            # This is the EXACT format Design2CodeBuilder writes
            # See: swe_rl/tasks/builders/design2code.py lines 237-252
            metadata = {
                "instance_id": "design2code_0001",
                "problem_statement": "Generate HTML/CSS code...",
                "test_cmd": "",
                "fail_to_pass": "[]",
                "pass_to_pass": "[]",
                "serve_cmd": "python -m http.server 8000 --bind 0.0.0.0",
                "serve_port": 8000,
                "reference_image_path": str(task_dir / "reference.png"),
                "reference_html_path": str(task_dir / "reference.html"),
                "webpage_id": "1002",
                "category": "unknown",
                "task_type": "design2code",
            }

            # Write metadata.json
            with open(task_dir / "metadata.json", "w") as f:
                json.dump(metadata, f)

            # Create required files
            (task_dir / "reference.png").touch()
            (task_dir / "reference.html").touch()
            (task_dir / "Dockerfile").write_text("FROM python:3.12\n")

            # Load and verify
            spec = TaskSpec.from_metadata(task_dir)

            assert spec.instance_id == "design2code_0001"
            assert spec.task_type == "design2code"
            assert spec.is_design2code is True
            assert spec.reference_image_path == str(task_dir / "reference.png")
            assert spec.reference_html_path == str(task_dir / "reference.html")
            assert spec.serve_cmd == "python -m http.server 8000 --bind 0.0.0.0"
            assert spec.serve_port == 8000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
