#!/bin/bash
# Run ChromiumRL benchmark and compare to baseline
#
# Usage:
#   ./scripts/run_chromiumrl_benchmark.sh              # Run 5 samples
#   ./scripts/run_chromiumrl_benchmark.sh --samples 10 # Run 10 samples
#   ./scripts/run_chromiumrl_benchmark.sh --skip-run   # Compare existing results only

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Defaults
NUM_SAMPLES=5
SKIP_RUN=false
BASELINE_VERSION="v1"
SAVE_VERSION=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --skip-run)
            SKIP_RUN=true
            shift
            ;;
        --baseline)
            BASELINE_VERSION="$2"
            shift 2
            ;;
        --save-as)
            SAVE_VERSION="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--samples N] [--skip-run] [--baseline vX] [--save-as vY]"
            exit 1
            ;;
    esac
done

echo "========================================"
echo "ChromiumRL Benchmark Runner"
echo "========================================"
echo "Samples: $NUM_SAMPLES"
echo "Baseline: $BASELINE_VERSION"
echo ""

if [ "$SKIP_RUN" = false ]; then
    echo "Running Design2Code tasks..."
    echo ""

    for i in $(seq 0 $((NUM_SAMPLES - 1))); do
        TASK_ID=$(printf "design2code_%04d" $i)
        echo "[$((i+1))/$NUM_SAMPLES] Running $TASK_ID..."

        # Run with official eval
        ./scripts/run_all_tasks.sh --task "$TASK_ID" --design2code-official 2>&1 | tail -5

        echo ""
    done

    echo "All tasks completed."
    echo ""
fi

echo "========================================"
echo "Comparing to baseline $BASELINE_VERSION"
echo "========================================"

python3 scripts/compare_chromiumrl_versions.py \
    --baseline "$BASELINE_VERSION" \
    --current-dir output/

# Optionally save as new version
if [ -n "$SAVE_VERSION" ]; then
    echo ""
    echo "Saving as $SAVE_VERSION..."

    # Extract current metrics and save
    python3 -c "
import json
from pathlib import Path
from scripts.compare_chromiumrl_versions import load_current_from_output

current = load_current_from_output(Path('output/'))
current['version'] = '$SAVE_VERSION'
current['date'] = '$(date +%Y-%m-%d)'
current['description'] = 'ChromiumRL $SAVE_VERSION'

with open('baselines/chromiumrl_${SAVE_VERSION}_baseline.json', 'w') as f:
    json.dump(current, f, indent=2)

print(f'Saved to baselines/chromiumrl_${SAVE_VERSION}_baseline.json')
"
fi

echo ""
echo "========================================"
echo "Done!"
echo "========================================"
