#!/bin/bash
# train_skyrl.sh - Launch SkyRL training for SWE-bench visual tasks
#
# Usage:
#   ./scripts/train_skyrl.sh                    # Default GRPO training
#   ./scripts/train_skyrl.sh --dry-run          # Validate without training
#   ./scripts/train_skyrl.sh --epochs 3         # Custom epochs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Check if running inside Ray container
if [[ -z "${RAY_ADDRESS:-}" ]]; then
    echo "Not running inside Ray cluster. Use docker compose to start training:"
    echo ""
    echo "  # Start Ray cluster"
    echo "  docker compose -f docker-compose.ray.yml up -d"
    echo ""
    echo "  # Run training"
    echo "  docker compose -f docker-compose.ray.yml exec ray-head python scripts/train_skyrl.py"
    echo ""
    exit 1
fi

# Default config
CONFIG="${CONFIG:-configs/skyrl/grpo_swebench.yaml}"

# Prepare data if not exists
if [[ ! -f "data/swebench/train.parquet" ]]; then
    echo "Preparing SWE-bench data..."
    python -m swe_rl.skyrl.data.parquet_converter -o data/swebench
fi

# Run training
echo "Starting SkyRL training..."
echo "Config: $CONFIG"
echo ""

python scripts/train_skyrl.py --config "$CONFIG" "$@"
