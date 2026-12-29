"""Run Phase IV JPubE partial identification, sensitivity frontier, and extrapolation validation."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from laffer_curve.jpube_phase4 import run_all_phase4

if __name__ == "__main__":
    run_all_phase4(REPO)
