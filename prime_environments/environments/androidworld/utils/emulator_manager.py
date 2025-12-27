"""
Emulator Pool Manager for AndroidWorld (Dockerized Version)

Manages multiple Android emulator instances via Docker containers.
"""

import asyncio
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Optional

from android_world.env import interface
from android_world.env.env_launcher import load_and_setup_env
from loguru import logger


@dataclass
class EmulatorInstance:
    """Represents a single running emulator instance."""
    instance_id: int
    console_port: int
    grpc_port: int
    env: interface.AsyncAndroidEnv

    @property
    def serial(self) -> str:
        """ADB device serial identifier."""
        # When using Docker port mapping, the serial is usually localhost:port
        # or emulator-port if auto-discovered. We prefer localhost:port for certainty.
        return f"localhost:{self.console_port + 1}"  # ADB port is usually console + 1


class EmulatorPool:
    """
    Manages a pool of Dockerized Android emulators.
    """

    def __init__(self, size: int, perform_emulator_setup: bool = False):
        self.size = size
        self.perform_emulator_setup = perform_emulator_setup
        self.instances: list[EmulatorInstance] = []
        self.available: Optional[asyncio.Queue] = None
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=size, thread_name_prefix="emulator-grpc")
        self.image_name = "android_world_budtmo"  # Name of your built image

        logger.info(f"DockerEmulatorPool created with size={size}, image={self.image_name}")

    async def ensure_initialized(self):
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            logger.info(f"Initializing DockerPool with {self.size} containers...")
            await self._initialize()
            self._initialized = True

    async def _initialize(self):
        self.available = asyncio.Queue()
        tasks = [self._launch_container(i) for i in range(self.size)]
        self.instances = await asyncio.gather(*tasks)
        
        for instance in self.instances:
            await self.available.put(instance)

    async def _launch_container(self, instance_id: int) -> EmulatorInstance:
        console_port, grpc_port = self._calculate_ports(instance_id)
        container_name = f"android_world_{instance_id}"
        
        # ADB port is traditionally console_port + 1 (e.g., 5555)
        adb_port = console_port + 1

        logger.info(f"Launching container {container_name} (Host Ports: Console={console_port}, ADB={adb_port}, gRPC={grpc_port})")

        # 1. Cleanup existing container
        subprocess.run(f"docker rm -f {container_name}", shell=True, stderr=subprocess.DEVNULL)

        # 2. Run Docker Container
        # We map Host:5554 -> Container:5554 (Console)
        # We map Host:5555 -> Container:5555 (ADB)
        # We map Host:8554 -> Container:8554 (gRPC)
        # We also map Host:5000 -> Container:5000 (HTTP API, if needed, offset by instance)
        # Note: budtmo image typically exposes 5554/5555 for emulator and 6080 for VNC.
        cmd = (
            f"docker run -d --privileged "
            f"--device /dev/kvm "
            f"--name {container_name} "
            f"-p {console_port}:5554 "
            f"-p {adb_port}:5555 "
            f"-p {grpc_port}:8554 "
            f"{self.image_name}"
        )
        
        subprocess.run(cmd, shell=True, check=True)

        # 3. Wait for boot & Connect ADB
        # serial = f"localhost:{adb_port}"
        # We need to explicitly connect because docker mapped ports aren't auto-discovered
        await self._wait_for_docker_boot_and_connect(adb_port)

        # 4. Connect AndroidWorld Interface
        logger.debug(f"Connecting to AndroidWorld on gRPC {grpc_port}...")
        loop = asyncio.get_event_loop()
        android_env = await loop.run_in_executor(
            self._executor,
            lambda: load_and_setup_env(
                console_port=console_port,
                grpc_port=grpc_port,
                emulator_setup=self.perform_emulator_setup and instance_id == 0,
                freeze_datetime=True,
                adb_path="adb" # Assume adb is in host PATH
            ),
        )

        return EmulatorInstance(
            instance_id=instance_id,
            console_port=console_port,
            grpc_port=grpc_port,
            env=android_env,
        )

    async def _wait_for_docker_boot_and_connect(self, adb_port: int, timeout: int = 300):
        start = time.time()
        serial = f"localhost:{adb_port}"
        
        while time.time() - start < timeout:
            # Try connecting
            subprocess.run(f"adb connect {serial}", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            # Check boot completion
            res = subprocess.run(
                f"adb -s {serial} shell getprop sys.boot_completed",
                shell=True, capture_output=True, text=True
            )
            
            if res.returncode == 0 and "1" in res.stdout:
                logger.info(f"Container on port {adb_port} is ready.")
                return True
            
            await asyncio.sleep(2)
            
        raise RuntimeError(f"Timeout waiting for container {serial}")

    def _calculate_ports(self, instance_id: int) -> tuple[int, int]:
        # Console: 5554, 5556, ...
        # ADB: 5555, 5557, ... (Implied)
        # gRPC: 8554, 8555, ...
        console = 5554 + (instance_id * 2)
        grpc = 8554 + instance_id
        return console, grpc

    async def acquire(self) -> EmulatorInstance:
        await self.ensure_initialized()
        return await self.available.get()

    async def release(self, instance: EmulatorInstance):
        await self.available.put(instance)

    def cleanup(self):
        logger.info("Cleaning up Docker containers...")
        self._executor.shutdown(wait=False)
        for i in range(self.size):
            subprocess.run(f"docker rm -f android_world_{i}", shell=True)
