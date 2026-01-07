#!/usr/bin/env python3
"""
Simple agent test - finds and fixes an obvious bug.
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from swe_rl.agent.codeact_agent import CodeActAgent
from swe_rl.config import LLMConfig

# Simple mock codebase with obvious bug
MOCK_FILES = {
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
            # Check if bug is fixed
            if "a - b" in MOCK_FILES.get("src/utils/calculator.js", ""):
                return {"exec_result": "✓ All 4 tests passed", "exit_code": 0}
            else:
                return {"exec_result": "✗ 1 test failed: subtract(5, 3) expected 2 but got 8", "exit_code": 1}
        return {"exec_result": f"Executed: {cmd}", "exit_code": 0}

    elif action_type == "submit":
        return {"submitted": True}

    return {"error": f"Unknown action: {action_type}"}


async def main():
    problem = """## Bug: subtract function returns wrong result

The subtract function in calculator.js returns incorrect values.

**Reproduction:**
```js
subtract(5, 3)  // Returns 8, expected 2
subtract(10, 4) // Returns 14, expected 6
```

Please find and fix the bug."""

    print("=" * 60)
    print("Agent Bug Fix Demo")
    print("=" * 60)
    print(f"\nProblem:\n{problem}\n")
    print("=" * 60)

    config = LLMConfig(max_tokens=1024)
    agent = CodeActAgent(config)
    agent.reset(problem)

    obs = {"files": list(MOCK_FILES.keys())}

    for step in range(15):
        print(f"\n--- Step {step + 1} ---")

        action = await agent.act(obs)
        thought = action.get("thought", "")
        action_type = action.get("type", "unknown")

        print(f"💭 Thought: {thought[:300]}...")
        print(f"⚡ Action: {action_type}")

        if action_type == "edit":
            print(f"   Editing: {action.get('path')}")
            # Show the key change
            content = action.get("content", "")
            if "a - b" in content:
                print("   ✅ Fix applied: changed 'a + b' to 'a - b' in subtract()")

        obs = simulate_action(action)

        if "exec_result" in obs:
            print(f"📋 Result: {obs['exec_result']}")
        elif "file_content" in obs:
            print(f"📄 Read: {obs['path']} ({len(obs['file_content'])} chars)")
        elif "success" in obs:
            print(f"✅ {obs['message']}")
        elif "submitted" in obs:
            print("\n" + "=" * 60)
            print("🎉 FIX SUBMITTED!")
            print("=" * 60)
            print("\nFinal code:")
            print("-" * 40)
            print(MOCK_FILES["src/utils/calculator.js"])
            print("-" * 40)
            break
        elif "error" in obs:
            print(f"❌ {obs['error']}")

    print(f"\nTokens used: ~{agent.get_token_usage()['estimated_tokens']}")


if __name__ == "__main__":
    asyncio.run(main())
