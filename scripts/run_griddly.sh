#!/usr/bin/env bash
#
# Convenience wrapper for running one Griddly task through the production
# Docker/Ray/Android flow. The full orchestrator remains run_all_tasks.sh.
#
# Usage:
#   ./scripts/run_griddly.sh [task_id] [extra run_all_tasks.sh args...]
#
# Examples:
#   ./scripts/run_griddly.sh
#   ./scripts/run_griddly.sh 2D_Embodied_Manipulation_With_Inventory --visible
#   ./scripts/run_griddly.sh 2D_Embodied_Manipulation_With_Inventory/human_20260517_214020_975489836_001 --model gemini-2.5-pro

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

TASK_ID="${1:-2D_Embodied_Manipulation_With_Inventory}"
if [[ $# -gt 0 ]]; then
  shift
fi

MODEL_ARG=()
if [[ " $* " != *" --model "* ]]; then
  MODEL_ARG=(--model "${GEMINI_MODEL:-gemini-2.5-pro}")
fi

exec "$SCRIPT_DIR/run_all_tasks.sh" \
  --task "$TASK_ID" \
  "${MODEL_ARG[@]}" \
  "$@"
