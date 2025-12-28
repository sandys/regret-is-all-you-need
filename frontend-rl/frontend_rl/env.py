import asyncio
import docker
import logging
import time
import subprocess
from typing import Dict, Any, Tuple

from .browser.cdp_client import CDPClient
from .rewards.visual import compute_screenshot_similarity

logger = logging.getLogger(__name__)

class FrontendEnv:
    """
    RL Environment for Frontend Tasks.
    """
    
    def __init__(self, cdp_url: str = None):
        self.docker_client = docker.from_env()
        self.cdp_url = cdp_url
        self.cdp: CDPClient = None
        self.task_container = None
        self.gold_screenshot = None
        
    async def reset(self, task_config: Dict[str, Any], gold_screenshot: str = None) -> Dict[str, Any]:
        """
        Reset environment for a new task.
        """
        self.cleanup()
        self.gold_screenshot = gold_screenshot
        
        # 1. Start Task Container
        logger.info(f"Starting task container: {task_config['image']}")
        self.task_container = self.docker_client.containers.run(
            task_config['image'],
            detach=True,
            network="app_frontend-rl-net",
            name=f"task_{int(time.time())}",
            command="tail -f /dev/null"
        )
        
        # 2. Setup Android Connection
        if not self.cdp:
            if self.cdp_url:
                logger.info(f"Connecting to CDP at {self.cdp_url}")
                self.cdp = CDPClient(self.cdp_url)
                await self.cdp.connect()
            else:
                # Fallback to local ADB forward (assumes runner has adb connected)
                logger.warning("No CDP URL provided, assuming localhost:9222 via ADB forward")
                self.cdp = CDPClient("http://localhost:9222")
                await self.cdp.connect()
            
        # 3. Setup Initial State
        if "setup_script" in task_config:
            # Check if container is running before exec
            self.task_container.reload()
            if self.task_container.status != 'running':
                 logger.error("Task container is not running!")
                 raise RuntimeError("Task container failed to start")
            self.task_container.exec_run(task_config["setup_script"])
            
        # 4. Navigate to Task
        await asyncio.sleep(2)
        url = f"http://{self.task_container.name}:{task_config['port']}"
        await self.cdp.send("Page.navigate", {"url": url})
        await asyncio.sleep(2)
        
        # 5. Capture Observation
        obs = await self.capture_observation()
        return obs

    async def step(self, action: Dict[str, Any]) -> Tuple[Dict, float, bool, Dict]:
        logger.info(f"Executing action: {action.get('type')}")
        
        if action.get("type") == "write_file":
            path = action["path"]
            content = action["content"]
            escaped_content = content.replace('"', '\\"')
            cmd = f"sh -c 'echo \"{escaped_content}\" > {path}'"
            self.task_container.exec_run(cmd)
            
        await self.cdp.send("Page.reload")
        await asyncio.sleep(3)
        
        current_screenshot = await self.capture_screenshot()
        
        reward = 0.0
        if self.gold_screenshot:
            reward = compute_screenshot_similarity(self.gold_screenshot, current_screenshot)
            logger.info(f"Visual Reward: {reward:.4f}")
        
        return {"screenshot": current_screenshot}, reward, False, {}

    async def capture_screenshot(self) -> str:
        res = await self.cdp.send("Page.captureScreenshot", {"format": "png"})
        return res["data"]

    async def capture_observation(self):
        return {"screenshot": await self.capture_screenshot()}

    def cleanup(self):
        if self.task_container:
            try:
                self.task_container.remove(force=True)
            except:
                pass
        
    async def close(self):
        self.cleanup()
        if self.cdp:
            await self.cdp.close()
