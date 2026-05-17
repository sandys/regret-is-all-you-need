# W8-RL OpenEnv Server Dockerfile
#
# Runs the OpenEnv-compatible environment server.
# Per OpenEnv spec, this is a standalone server that exposes:
#   - POST /reset: Initialize new episode
#   - POST/WebSocket /step: Execute action
#   - GET /state: Get current state
#   - POST /close: Clean up resources

FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy the entire w8-rl package
COPY . .

# Install the package with all dependencies
RUN pip install --no-cache-dir -e .

# Environment variables
ENV W8RL_CDP_URL=http://localhost:9224
ENV W8RL_DOCKER_NETWORK=griddly-ray-w8-rl
ENV W8RL_MAX_TURNS=30
ENV W8RL_DATASET=verified

# Expose the server port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/health', timeout=5).raise_for_status()" || exit 1

# Run the server
CMD ["uvicorn", "w8_rl.openenv.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
