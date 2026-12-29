"""Run Phase V JPubE local welfare reconstruction, B7N-B6N direct test, net fiscal financing & audits."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from laffer_curve.jpube_phase5 import run_all_phase5

if __name__ == "__main__":
    run_all_phase5(REPO)
