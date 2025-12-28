import asyncio
import logging
from frontend_rl.env import FrontendEnv

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def main():
    logger.info("Initializing Frontend RL Environment...")
    # Use 9224 which we verified works with socat
    env = FrontendEnv(cdp_url="http://android:9224")
    
    try:
        # --- PHASE 1: GENERATE GOLD STATE ---
        logger.info("PHASE 1: Generating GOLD State (Green Hello World)...")
        
        task_config = {
            "image": "python:3.10-slim",
            "repo": "demo/repo",
            "port": 3000
        }
        
        # Reset and Start Container
        # We manually setup the server since env.reset won't do it unless we pass setup_script
        # But for Phase 1 we want to control it
        await env.reset(task_config)
        
        # Setup Fixed State
        env.task_container.exec_run("sh -c 'echo \"<html><body><h1 style=\\\"color:green\\\">Hello Android World!</h1></body></html>\" > index.html'")
        env.task_container.exec_run("sh -c 'python3 -m http.server 3000 &'", detach=True)
        
        await asyncio.sleep(2)
        # Navigate
        url = f"http://{env.task_container.name}:3000"
        await env.cdp.send("Page.navigate", {"url": url})
        await asyncio.sleep(2)
        
        gold_obs = await env.capture_observation()
        env.gold_screenshot = gold_obs["screenshot"]
        logger.info(f"Captured GOLD screenshot ({len(env.gold_screenshot)} bytes)")
        
        # --- PHASE 2: BUGGY STATE ---
        logger.info("\nPHASE 2: Resetting to BUGGY State (Red Hello World)...")
        env.task_container.exec_run("sh -c 'echo \"<html><body><h1 style=\\\"color:red\\\">Hello Android World!</h1></body></html>\" > index.html'")
        await env.cdp.send("Page.reload")
        await asyncio.sleep(2)
        
        # --- PHASE 3: AGENT FIX ---
        logger.info("\nPHASE 3: Simulating Agent Action (Applying Fix)...")
        agent_action = {
            "type": "write_file",
            "path": "index.html",
            "content": "<html><body><h1 style=\"color:green\">Hello Android World!</h1></body></html>"
        }
        
        obs, reward, done, info = await env.step(agent_action)
        
        if reward > 0.95:
            logger.info("SUCCESS: Agent fixed the visual bug!")
        else:
            logger.error(f"FAILURE: Reward too low ({reward}).")

    except Exception as e:
        logger.error(f"Demo failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await env.close()

if __name__ == "__main__":
    asyncio.run(main())
