"""Run one Griddly task directly through GriddlyEnv.

The production eval path is scripts/run_all_tasks.sh. This helper is kept for
low-level debugging inside a worker container.
"""

import asyncio
import os
import sys
import argparse
from pathlib import Path

# Add project root to path
# This allows running from rollout-openenv/ as: python scripts/play_griddly.py
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from w8_rl.env.griddly_env import GriddlyEnv
except ImportError as e:
    print(f"Error importing GriddlyEnv: {e}")
    print(f"sys.path: {sys.path}")
    sys.exit(1)


async def main():
    parser = argparse.ArgumentParser(description="Run one Griddly task directly")
    parser.add_argument(
        "task_id",
        nargs="?",
        default=os.environ.get("TASK_ID", "2D_Embodied_Manipulation_With_Inventory"),
        help="Task ID under tasks/ (default: 2D_Embodied_Manipulation_With_Inventory)",
    )
    args = parser.parse_args()

    task_id = args.task_id
    print(f"Running task: {task_id}")

    # Initialize environment
    try:
        env = GriddlyEnv(task_id)

        # Run the agent loop
        success = await env.run()

        if success:
            print("SUCCESS")
            sys.exit(0)
        else:
            print("FAILURE")
            sys.exit(1)

    except Exception as e:
        print(f"Runtime error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
