"""
Script to run Griddly game task in rollout-openenv environment.
Usage: python scripts/play_griddly.py
"""

import asyncio
import os
import sys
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
    task_id = "griddly_game_0001"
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
