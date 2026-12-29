"""Run Phase III JPubE identification extensions (2A WEO forecasts, 4 VAT waterfall, 6 global audit)."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from laffer_curve.jpube_phase3 import run_all_phase3

if __name__ == "__main__":
    run_all_phase3(REPO)
