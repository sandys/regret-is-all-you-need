#!/usr/bin/env python3
"""
Main entry point for trajectory collection.

Usage:
    python scripts/collect.py --task chartjs__Chart.js-8650
    python scripts/collect.py --repo chartjs/Chart.js
    python scripts/collect.py --task task1 task2 task3
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from swe_rl.collection.collect import main

if __name__ == "__main__":
    main()
