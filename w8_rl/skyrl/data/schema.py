"""
Parquet schema definitions for SkyRL data format.

Defines the schema for storing SWE-bench tasks in parquet format
compatible with SkyRL's data loading.
"""

import pyarrow as pa

# Schema for SWE-bench tasks in SkyRL format
SWEBENCH_PARQUET_SCHEMA = pa.schema([
    # === Task identification ===
    ("instance_id", pa.string()),
    ("repo", pa.string()),

    # === Problem input ===
    ("problem_statement", pa.string()),
    ("base_commit", pa.string()),

    # === Gold solution (for reward computation) ===
    ("gold_patch", pa.string()),
    ("fail_to_pass", pa.string()),  # JSON list of tests
    ("pass_to_pass", pa.string()),  # JSON list of tests

    # === Environment config ===
    ("install_cmd", pa.string()),
    ("test_cmd", pa.string()),
    ("serve_cmd", pa.string()),
    ("serve_port", pa.int32()),

    # === Language-specific ===
    ("language", pa.string()),  # "python" or "javascript"
    ("python_version", pa.string()),
    ("node_version", pa.string()),

    # === Metadata ===
    ("difficulty", pa.string()),
    ("ui_type", pa.string()),
    ("version", pa.string()),

    # === Curation (optional) ===
    ("golden_reasoning_trace", pa.string()),
    ("curated", pa.bool_()),
    ("bug_type", pa.string()),
    ("fix_complexity", pa.string()),
])


# Minimal schema for quick loading (smaller memory footprint)
SWEBENCH_MINIMAL_SCHEMA = pa.schema([
    ("instance_id", pa.string()),
    ("repo", pa.string()),
    ("problem_statement", pa.string()),
    ("gold_patch", pa.string()),
    ("fail_to_pass", pa.string()),
])


def get_schema(minimal: bool = False) -> pa.Schema:
    """
    Get the parquet schema.

    Args:
        minimal: If True, return minimal schema for memory efficiency

    Returns:
        PyArrow Schema
    """
    return SWEBENCH_MINIMAL_SCHEMA if minimal else SWEBENCH_PARQUET_SCHEMA
