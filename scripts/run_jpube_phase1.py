"""Run Phase I JPubE empirical analyses (1A, 1B, 1C, 2B, 2C)."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from laffer_curve.jpube_phase1 import run_all_phase1

if __name__ == "__main__":
    run_all_phase1(REPO)
