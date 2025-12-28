#!/usr/bin/env python3
"""
Test the agent in a multi-step loop with simulated environment.
Shows the full reasoning chain and code generation.
"""

import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from swe_rl.agent.codeact_agent import CodeActAgent
from swe_rl.config import LLMConfig

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Simulated file system for the agent to explore
MOCK_FILES = {
    "src/components/Button.js": """import React from 'react';
import './Button.css';

export const Button = ({ onClick, children, disabled }) => {
  return (
    <button
      className="btn"
      onClick={onClick}
      disabled={disabled}
    >
      {children}
    </button>
  );
};
""",
    "src/components/Button.css": """.btn {
  padding: 10px 20px;
  border: none;
  cursor: pointer;
  background: #007bff;
  color: white;
}

.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
""",
    "src/components/LoginForm.js": """import React, { useState } from 'react';
import { Button } from './Button';
import './LoginForm.css';

export const LoginForm = () => {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    // API call would go here
  };

  return (
    <form onSubmit={handleSubmit} className="login-form">
      <input
        type="email"
        value={email}
        onChange={(e) => setEmail(e.target.value)}
        placeholder="Email"
      />
      <input
        type="password"
        value={password}
        onChange={(e) => setPassword(e.target.value)}
        placeholder="Password"
      />
      <Button onClick={handleSubmit} disabled={loading}>
        {loading ? 'Loading...' : 'Login'}
      </Button>
    </form>
  );
};
""",
    "src/components/LoginForm.css": """.login-form {
  display: flex;
  flex-direction: column;
  gap: 10px;
  max-width: 300px;
}

.login-form input {
  padding: 10px;
  border: 1px solid #ccc;
}

/* BUG: Button has pointer-events: none on mobile */
@media (max-width: 768px) {
  .login-form .btn {
    pointer-events: none;
  }
}
""",
}


def simulate_action(action: dict) -> dict:
    """Simulate executing an action and return observation."""
    action_type = action.get("type", "unknown")

    if action_type == "search":
        query = action.get("query", "").lower()
        matches = [f for f in MOCK_FILES.keys() if query in f.lower() or query in MOCK_FILES[f].lower()]
        return {"search_results": matches, "query": query}

    elif action_type == "read":
        path = action.get("path", "")
        # Normalize path
        path = path.lstrip("./")
        if path in MOCK_FILES:
            return {"file_content": MOCK_FILES[path], "path": path}
        else:
            return {"error": f"File not found: {path}", "available_files": list(MOCK_FILES.keys())}

    elif action_type == "edit":
        path = action.get("path", "").lstrip("./")
        content = action.get("content", "")
        if path in MOCK_FILES:
            MOCK_FILES[path] = content
            return {"success": True, "path": path, "message": "File updated successfully"}
        else:
            return {"error": f"File not found: {path}"}

    elif action_type == "exec":
        command = action.get("command", "")
        if "test" in command.lower():
            return {"exec_result": "All tests passed!", "exit_code": 0}
        elif "npm" in command.lower():
            return {"exec_result": "npm command executed successfully", "exit_code": 0}
        else:
            return {"exec_result": f"Executed: {command}", "exit_code": 0}

    elif action_type == "submit":
        return {"submitted": True, "message": "Fix submitted for review"}

    else:
        return {"error": f"Unknown action type: {action_type}"}


async def run_agent_loop(max_steps: int = 10):
    """Run the agent in a loop until it submits or reaches max steps."""

    problem = """## Bug Report: Login button not clickable on mobile

**Description:**
The login button on the login form is not clickable on mobile devices. Users report that tapping the button does nothing. The button works fine on desktop.

**Steps to reproduce:**
1. Open the login page on a mobile device (or use mobile emulation)
2. Enter email and password
3. Try to tap the Login button
4. Nothing happens - the button doesn't respond to taps

**Expected behavior:**
The login button should submit the form when tapped on mobile.

**Environment:**
- Tested on iPhone Safari and Android Chrome
- Works fine on desktop browsers
"""

    print("=" * 70)
    print("SWE-RL Agent Demo - Multi-step Bug Fixing")
    print("=" * 70)
    print(f"\n📋 Problem Statement:\n{problem}")
    print("=" * 70)

    config = LLMConfig(max_tokens=1024, temperature=0.0)
    agent = CodeActAgent(config)
    agent.reset(problem)

    observation = {"files": list(MOCK_FILES.keys()), "current_dir": "/app"}

    for step in range(max_steps):
        print(f"\n{'─' * 70}")
        print(f"🔄 STEP {step + 1}")
        print("─" * 70)

        # Get action from agent
        action = await agent.act(observation)

        thought = action.get("thought", "No thought")
        action_type = action.get("type", "unknown")

        print(f"\n💭 THOUGHT:\n{thought}")
        print(f"\n⚡ ACTION: {action_type}")
        print(f"   Details: {json.dumps({k: v for k, v in action.items() if k != 'thought'}, indent=2)}")

        # Execute action
        observation = simulate_action(action)

        print(f"\n👁️ OBSERVATION:")
        if "file_content" in observation:
            content = observation["file_content"]
            print(f"   File: {observation.get('path')}")
            print(f"   Content ({len(content)} chars):")
            for i, line in enumerate(content.split('\n')[:20], 1):
                print(f"   {i:3}: {line}")
            if len(content.split('\n')) > 20:
                print(f"   ... ({len(content.split(chr(10))) - 20} more lines)")
        elif "search_results" in observation:
            print(f"   Found {len(observation['search_results'])} files matching '{observation['query']}':")
            for f in observation["search_results"]:
                print(f"   - {f}")
        elif "success" in observation:
            print(f"   ✅ {observation.get('message', 'Success')}")
        elif "error" in observation:
            print(f"   ❌ {observation['error']}")
        elif "submitted" in observation:
            print(f"   🎉 {observation['message']}")
        else:
            print(f"   {json.dumps(observation, indent=2)}")

        # Check if done
        if action_type == "submit":
            print("\n" + "=" * 70)
            print("✅ AGENT COMPLETED - Fix submitted!")
            print("=" * 70)

            # Show the final edited file
            css_file = "src/components/LoginForm.css"
            print(f"\n📝 FINAL CODE ({css_file}):")
            print("─" * 70)
            print(MOCK_FILES[css_file])
            print("─" * 70)
            break
    else:
        print("\n" + "=" * 70)
        print("⚠️ MAX STEPS REACHED")
        print("=" * 70)

    print(f"\n📊 Token usage estimate: {agent.get_token_usage()}")


if __name__ == "__main__":
    asyncio.run(run_agent_loop())
