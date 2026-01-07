"""
Convert SWE-bench datasets to parquet format for SkyRL training.

Supports both:
- SWE-bench Verified (Python tasks)
- SWE-bench Multimodal (JavaScript tasks)
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Iterator, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from swe_rl.tasks.swebench_loader import (
    SWEBenchVerifiedLoader,
    SWEBenchMultimodalLoader,
)
from swe_rl.tasks.task import Task
from swe_rl.skyrl.data.schema import SWEBENCH_PARQUET_SCHEMA

logger = logging.getLogger(__name__)


def task_to_row(task: Task) -> dict:
    """
    Convert a Task object to a parquet row.

    Args:
        task: Task object from SWE-bench loader

    Returns:
        Dictionary matching SWEBENCH_PARQUET_SCHEMA
    """
    return {
        # Task identification
        "instance_id": task.instance_id,
        "repo": task.repo,

        # Problem input
        "problem_statement": task.problem_statement,
        "base_commit": task.base_commit,

        # Gold solution
        "gold_patch": task.patch,
        "fail_to_pass": task.fail_to_pass or "[]",
        "pass_to_pass": task.pass_to_pass or "[]",

        # Environment config
        "install_cmd": task.install_cmd,
        "test_cmd": task.test_cmd,
        "serve_cmd": task.serve_cmd or "",
        "serve_port": task.serve_port or 0,

        # Language-specific
        "language": task.language,
        "python_version": task.python_version or "",
        "node_version": task.node_version or "",

        # Metadata
        "difficulty": task.difficulty or "",
        "ui_type": task.ui_type or "",
        "version": task.version or "",

        # Curation
        "golden_reasoning_trace": task.golden_reasoning_trace or "",
        "curated": task.curated,
        "bug_type": task.bug_type or "",
        "fix_complexity": task.fix_complexity or "",
    }


def convert_swebench_to_parquet(
    output_path: str,
    dataset: str = "verified",
    limit: Optional[int] = None,
    curated_only: bool = False,
    ui_only: bool = True,
    train_ratio: float = 0.9,
) -> dict:
    """
    Convert SWE-bench dataset to parquet format.

    Args:
        output_path: Directory to write parquet files
        dataset: "verified" or "multimodal"
        limit: Optional limit on number of tasks
        curated_only: If True, only include curated tasks
        ui_only: If True, only include tasks with UI components
        train_ratio: Ratio of tasks to put in train vs validation set

    Returns:
        Dictionary with conversion statistics
    """
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load appropriate dataset
    if dataset == "verified":
        loader = SWEBenchVerifiedLoader(ui_only=ui_only)
    elif dataset == "multimodal":
        loader = SWEBenchMultimodalLoader()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Collect all rows
    rows = []
    for i, task in enumerate(loader.iter_tasks(curated_only=curated_only)):
        if limit and i >= limit:
            break
        rows.append(task_to_row(task))

    if not rows:
        logger.warning("No tasks found matching criteria")
        return {"total": 0, "train": 0, "val": 0}

    # Split into train/val
    split_idx = int(len(rows) * train_ratio)
    train_rows = rows[:split_idx]
    val_rows = rows[split_idx:]

    # Write train parquet
    train_path = output_dir / "train.parquet"
    train_table = pa.Table.from_pylist(train_rows, schema=SWEBENCH_PARQUET_SCHEMA)
    pq.write_table(train_table, train_path)
    logger.info(f"Wrote {len(train_rows)} train tasks to {train_path}")

    # Write validation parquet
    val_path = output_dir / "validation.parquet"
    val_table = pa.Table.from_pylist(val_rows, schema=SWEBENCH_PARQUET_SCHEMA)
    pq.write_table(val_table, val_path)
    logger.info(f"Wrote {len(val_rows)} validation tasks to {val_path}")

    # Also write metadata
    metadata = {
        "dataset": dataset,
        "total_tasks": len(rows),
        "train_tasks": len(train_rows),
        "val_tasks": len(val_rows),
        "curated_only": curated_only,
        "ui_only": ui_only,
        "repos": list(set(r["repo"] for r in rows)),
    }
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "total": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }


def main():
    """CLI entry point for parquet conversion."""
    parser = argparse.ArgumentParser(
        description="Convert SWE-bench datasets to parquet for SkyRL training"
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="data/swebench",
        help="Output directory for parquet files",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["verified", "multimodal"],
        default="verified",
        help="Which SWE-bench dataset to convert",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of tasks to convert",
    )
    parser.add_argument(
        "--curated-only",
        action="store_true",
        help="Only include curated tasks",
    )
    parser.add_argument(
        "--all-repos",
        action="store_true",
        help="Include non-UI repos (for verified dataset)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Ratio of tasks for training (rest go to validation)",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Convert
    stats = convert_swebench_to_parquet(
        output_path=args.output_dir,
        dataset=args.dataset,
        limit=args.limit,
        curated_only=args.curated_only,
        ui_only=not args.all_repos,
        train_ratio=args.train_ratio,
    )

    print(f"\nConversion complete!")
    print(f"  Total tasks: {stats['total']}")
    print(f"  Train: {stats['train']}")
    print(f"  Validation: {stats['val']}")
    print(f"\nFiles written:")
    print(f"  {stats.get('train_path', 'N/A')}")
    print(f"  {stats.get('val_path', 'N/A')}")


if __name__ == "__main__":
    main()
