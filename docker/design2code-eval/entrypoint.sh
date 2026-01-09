#!/bin/bash
# Design2Code Evaluation Entrypoint
#
# Runs the evaluation wrapper with provided arguments.

set -e

# Default to help if no arguments
if [ $# -eq 0 ]; then
    echo "Design2Code Ground Truth Evaluation"
    echo ""
    echo "Usage:"
    echo "  docker run design2code-eval --reference ref.html --generated gen.html"
    echo "  docker run design2code-eval --reference-image ref.png --generated gen.html"
    echo ""
    echo "Options:"
    echo "  --reference       Path to reference HTML file"
    echo "  --reference-image Path to reference screenshot image"
    echo "  --generated       Path to generated HTML file (required)"
    echo "  --output          Output JSON file (default: stdout)"
    echo "  --debug           Enable debug output"
    echo "  --simple-only     Only compute simple metrics (SSIM, CLIP)"
    echo ""
    echo "Output metrics:"
    echo "  - block_match: Layout structure similarity"
    echo "  - text: Text content similarity"
    echo "  - position: Element position similarity"
    echo "  - color: Color accuracy (CIEDE2000)"
    echo "  - clip: CLIP visual similarity"
    echo "  - final_score: Weighted combination"
    exit 0
fi

# Run evaluation
exec python /app/evaluate.py "$@"
