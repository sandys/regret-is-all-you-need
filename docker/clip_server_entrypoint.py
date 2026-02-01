#!/usr/bin/env python3
"""
CLIP Server entrypoint.

Connects to Ray cluster and starts CLIPServer actor that serves all training workers.
"""
import os
import sys
import time
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("clip-server")


def main():
    import ray

    # Get Ray address from environment
    # MUST use Ray client protocol (ray://) for cross-container connections
    ray_address = os.environ.get("RAY_ADDRESS", "ray://ray-head:10001")

    logger.info(f"Connecting to Ray cluster at {ray_address}...")

    # Connect to existing Ray cluster
    ray.init(
        address=ray_address,
        namespace="w8rl",  # Use consistent namespace
        ignore_reinit_error=True,
    )

    logger.info("Connected to Ray cluster")
    logger.info(f"Ray nodes: {ray.nodes()}")

    # Import CLIPServer directly to avoid importing the entire rewards package
    # which has many dependencies (skimage, etc.) not needed for CLIP
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "clip_server",
        "/home/ray/app/w8_rl/rewards/clip_server.py"
    )
    clip_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clip_module)
    CLIPServer = clip_module.CLIPServer

    # Check if CLIPServer already exists
    try:
        existing = ray.get_actor("clip_server", namespace="w8rl")
        logger.info("CLIPServer already exists, reusing...")
        clip_server = existing
    except ValueError:
        logger.info("Creating new CLIPServer actor...")
        clip_server = CLIPServer.options(
            name="clip_server",
            namespace="w8rl",
            lifetime="detached",
            num_cpus=1,
        ).remote()

        # Load the model
        logger.info("Loading CLIP model...")
        result = ray.get(clip_server.load_model.remote())
        if result:
            logger.info("CLIP model loaded successfully!")
        else:
            logger.error("Failed to load CLIP model!")
            sys.exit(1)

    # Get stats
    stats = ray.get(clip_server.get_stats.remote())
    logger.info(f"CLIPServer stats: {stats}")

    # Keep the process running
    logger.info("CLIPServer ready and serving requests...")
    logger.info("Press Ctrl+C to stop")

    try:
        while True:
            time.sleep(60)
            # Periodic health check
            try:
                stats = ray.get(clip_server.get_stats.remote(), timeout=10)
                logger.debug(f"Health check OK: {stats}")
            except Exception as e:
                logger.warning(f"Health check failed: {e}")
    except KeyboardInterrupt:
        logger.info("Shutting down...")


if __name__ == "__main__":
    main()
