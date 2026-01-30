import asyncio
import logging
import os
import sys
from pathlib import Path

# Load .env file
from dotenv import load_dotenv
load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import ray
from w8_rl.tinker import (
    TinkerConfig,
    W8RLRenderer,
    TinkerEnvAdapter,
    init_ray_if_needed,
    load_tokenizer,
)
from w8_rl.tinker.dataset import load_griddly_tasks
from w8_rl.openhands.agent import OpenHandsAgent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("GriddlyTinker")

async def run_episode(env_adapter: TinkerEnvAdapter, renderer: W8RLRenderer, agent: OpenHandsAgent, max_steps: int):
    """Run a single episode following the GriddlyEnv.run() logic."""
    task_id = env_adapter.task_id
    logger.info(f"=== Starting Episode for Task: {task_id} ===")
    
    try:
        # 1. Initialize Episode
        obs, stop = await env_adapter.initial_observation()
        done = False
        step = 0
        
        while not done and step < max_steps:
            # 2. Get State from the last ObsRef
            # env_adapter stores the last ObsRef received from the actor
            obs_ref = env_adapter.last_obs_ref
            signals = obs_ref.signals
            
            visual_grid = signals.get("visual_grid", "No grid available")
            agent_pos = signals.get("agent_pos", "unknown")
            goal_pos = signals.get("goal_pos", "unknown")
            
            # 3. Print Visualisation (The "Normal Flow" logging)
            print(f"\n[GriddlyTinker] Step {step} | Pos: {agent_pos} | Goal: {goal_pos}")
            print(f"=== Map Visualization ===\n{visual_grid}\n==========================")
            
            # 4. Prepare Prompt using Tinker Renderer
            messages = renderer._build_messages(obs_ref, env_adapter._task_payload)
            prompt = messages[-1]["content"] if messages else "Move in the maze"
            
            # 5. Get Action from Gemini
            logger.info(f"Step {step}: Querying Gemini...")
            response = agent.gemini_model.generate_content([prompt])
            response_text = response.text.strip() if response else "up"
            
            # Map response to direction and wrap in <action> tags
            direction = "up"
            for d in ["up", "down", "left", "right"]:
                if d in response_text.lower():
                    direction = d
                    break
            action_text = f"<action>{direction}</action>"
            logger.info(f"Step {step}: Gemini chose {direction.upper()}")
            
            # 6. Execute Step via Tinker Adapter
            # We bypass real tokenization for simplicity in this flow,
            # but we use the adapter to maintain the Tinker interface.
            env_adapter._renderer.tokens_to_action = lambda x, text=action_text: text
            result = await env_adapter.step([0]) # Dummy token
            
            # 7. Log Result
            logger.info(f"Step {step} Result: Reward={result.reward:.4f}, Done={result.episode_done}")
            
            done = result.episode_done
            step += 1
            
        logger.info(f"=== Episode Complete: {task_id} | Total Steps: {step} | Total Reward: {env_adapter._total_reward:.4f} ===")
        
    except Exception as e:
        logger.error(f"Episode failed: {e}", exc_info=True)
    finally:
        await env_adapter.close()

async def main():
    # Initialize Ray
    init_ray_if_needed(address="ray://ray-head:10001")
    
    # Load Griddly Task
    tasks = load_griddly_tasks("tasks", limit=1)
    if not tasks:
        logger.error("No Griddly tasks found.")
        return
    task = tasks[0]
    
    # Setup Components
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    agent = OpenHandsAgent(model=gemini_model)
    
    # Tinker Renderer (uses Griddly logic added earlier)
    renderer = W8RLRenderer()
    
    # Create Adapter manually for a single run (Normal Flow)
    from w8_rl.tinker.dataset import W8RLEnvGroupBuilder
    builder = W8RLEnvGroupBuilder(
        task_id=task["instance_id"],
        task_payload=task,
        renderer=renderer,
        group_size=1
    )
    
    # Get the adapter
    envs = builder.make_envs()
    if not envs:
        logger.error("Failed to create environment adapter.")
        return
    
    # Run the episode
    await run_episode(envs[0], renderer, agent, max_steps=20)

if __name__ == "__main__":
    asyncio.run(main())