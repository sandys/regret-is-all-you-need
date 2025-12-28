#!/usr/bin/env python3
"""
Agent test with proper output saving - JSON trajectory, stats, and code diffs.
"""

import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from swe_rl.agent.codeact_agent import CodeActAgent
from swe_rl.collection.trajectory import Trajectory
from swe_rl.config import LLMConfig

# Output directory
OUTPUT_DIR = Path(__file__).parent.parent / "output"

# Simple mock codebase
ORIGINAL_FILES = {
    "src/utils/calculator.js": """// Calculator utility functions

export function add(a, b) {
  return a + b;
}

export function subtract(a, b) {
  return a + b;  // BUG: should be a - b
}

export function multiply(a, b) {
  return a * b;
}

export function divide(a, b) {
  if (b === 0) throw new Error("Division by zero");
  return a / b;
}
""",
}

# Working copy that agent can modify
MOCK_FILES = dict(ORIGINAL_FILES)


def simulate_action(action: dict) -> dict:
    """Simulate executing an action."""
    action_type = action.get("type", "unknown")

    if action_type == "search":
        query = action.get("query", "").lower()
        matches = [f for f in MOCK_FILES if query in f.lower() or query in MOCK_FILES[f].lower()]
        return {"search_results": matches}

    elif action_type == "read":
        path = action.get("path", "").lstrip("./")
        if path in MOCK_FILES:
            return {"file_content": MOCK_FILES[path], "path": path}
        return {"error": f"File not found: {path}"}

    elif action_type == "edit":
        path = action.get("path", "").lstrip("./")
        content = action.get("content", "")
        if path in MOCK_FILES:
            MOCK_FILES[path] = content
            return {"success": True, "message": f"Updated {path}"}
        return {"error": f"File not found: {path}"}

    elif action_type == "exec":
        cmd = action.get("command", "")
        if "test" in cmd.lower():
            if "a - b" in MOCK_FILES.get("src/utils/calculator.js", ""):
                return {"exec_result": "All 4 tests passed", "exit_code": 0}
            else:
                return {"exec_result": "FAIL: subtract(5,3) expected 2 but got 8", "exit_code": 1}
        return {"exec_result": f"Executed: {cmd}", "exit_code": 0}

    elif action_type == "submit":
        return {"submitted": True}

    return {"error": f"Unknown action: {action_type}"}


def generate_diff(original: str, modified: str, filename: str) -> str:
    """Generate a simple unified diff."""
    orig_lines = original.splitlines(keepends=True)
    mod_lines = modified.splitlines(keepends=True)

    diff_lines = [f"--- a/{filename}\n", f"+++ b/{filename}\n"]

    for i, (orig, mod) in enumerate(zip(orig_lines, mod_lines), 1):
        if orig != mod:
            diff_lines.append(f"@@ -{i},1 +{i},1 @@\n")
            diff_lines.append(f"-{orig.rstrip()}\n")
            diff_lines.append(f"+{mod.rstrip()}\n")

    return "".join(diff_lines) if len(diff_lines) > 2 else "No changes"


async def main():
    problem = """## Bug: subtract function returns wrong result

The subtract function in calculator.js returns incorrect values.

**Reproduction:**
```js
subtract(5, 3)  // Returns 8, expected 2
subtract(10, 4) // Returns 14, expected 6
```

Please find and fix the bug."""

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {run_dir}")
    print("=" * 60)

    # Initialize
    config = LLMConfig(max_tokens=1024)
    agent = CodeActAgent(config)
    agent.reset(problem)

    trajectory = Trajectory(
        instance_id=f"calculator-bug-{run_id}",
        problem_statement=problem,
        agent_model=config.model,
    )
    trajectory.start()

    obs = {"files": list(MOCK_FILES.keys())}
    api_calls = 0
    start_time = time.time()

    for step_num in range(15):
        print(f"\n--- Step {step_num + 1} ---")
        step_start = time.time()

        # Get action from agent
        action = await agent.act(obs)
        api_calls += 1

        thought = action.get("thought", "")
        action_type = action.get("type", "unknown")

        print(f"💭 Thought: {thought[:200]}...")
        print(f"⚡ Action: {action_type}")

        # Execute action
        obs = simulate_action(action)
        step_duration = time.time() - step_start

        # Record in trajectory
        traj_step = trajectory.add_step(
            observation=obs,
            action=action,
            thought=thought,
            metadata={"action_type": action_type}
        )
        traj_step.duration_seconds = step_duration

        # Check for success
        is_fixed = "a - b" in MOCK_FILES.get("src/utils/calculator.js", "")
        trajectory.add_reward(
            step_index=step_num,
            test_reward=1.0 if is_fixed else 0.0,
            composite_reward=1.0 if is_fixed else 0.0,
        )

        if action_type == "edit":
            print(f"   Editing: {action.get('path')}")
            if is_fixed:
                print("   ✅ Bug fixed!")

        if "submitted" in obs:
            trajectory.complete(success=is_fixed)
            print("\n🎉 Agent submitted fix!")
            break

    else:
        trajectory.complete(success=False, error="Max steps reached")

    total_time = time.time() - start_time

    # === SAVE OUTPUTS ===

    # 1. Save trajectory JSON
    trajectory_path = run_dir / "trajectory.json"
    trajectory.save(str(trajectory_path))
    print(f"\n📁 Saved trajectory: {trajectory_path}")

    # 2. Save final code
    for filename, content in MOCK_FILES.items():
        code_path = run_dir / "code" / filename
        code_path.parent.mkdir(parents=True, exist_ok=True)
        code_path.write_text(content)
    print(f"📁 Saved code: {run_dir}/code/")

    # 3. Save diff
    diff_path = run_dir / "changes.diff"
    all_diffs = []
    for filename in MOCK_FILES:
        if MOCK_FILES[filename] != ORIGINAL_FILES[filename]:
            diff = generate_diff(ORIGINAL_FILES[filename], MOCK_FILES[filename], filename)
            all_diffs.append(diff)
    diff_path.write_text("\n".join(all_diffs))
    print(f"📁 Saved diff: {diff_path}")

    # 4. Save stats JSON
    token_usage = agent.get_token_usage()
    stats = {
        "run_id": run_id,
        "instance_id": trajectory.instance_id,
        "success": trajectory.success,
        "total_steps": trajectory.total_steps,
        "api_calls": api_calls,
        "total_duration_seconds": round(total_time, 2),
        "avg_step_duration_seconds": round(total_time / max(trajectory.total_steps, 1), 2),
        "estimated_tokens": token_usage["estimated_tokens"],
        "final_test_reward": trajectory.final_test_reward,
        "started_at": trajectory.started_at,
        "completed_at": trajectory.completed_at,
        "agent_model": trajectory.agent_model,
        "files_modified": [f for f in MOCK_FILES if MOCK_FILES[f] != ORIGINAL_FILES[f]],
    }
    stats_path = run_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"📁 Saved stats: {stats_path}")

    # 5. Print summary
    print("\n" + "=" * 60)
    print("📊 RUN SUMMARY")
    print("=" * 60)
    print(json.dumps(stats, indent=2))

    # 6. Show the diff
    print("\n" + "=" * 60)
    print("📝 CODE CHANGES")
    print("=" * 60)
    print(diff_path.read_text())

    return run_dir


if __name__ == "__main__":
    run_dir = asyncio.run(main())
    print(f"\n✅ All outputs saved to: {run_dir}")
