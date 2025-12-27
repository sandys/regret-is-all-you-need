"""
Android Emulator Setup (Dockerized Compatibility Shim)
"""

import shutil
from pathlib import Path
from typing import Dict
from loguru import logger

def setup_emulator() -> Dict[str, str]:
    logger.info("Using Dockerized Emulator - Skipping local SDK setup.")
    if not shutil.which("adb"):
        raise RuntimeError("adb not found on host. Please install android-tools-adb or platform-tools.")
    return {}

def launch_emulator(env=None):
    logger.info("Emulator launch is handled by EmulatorPool via Docker.")
    return {}

def setup_and_launch_emulator():
    return {}
