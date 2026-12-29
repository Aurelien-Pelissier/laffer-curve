#!/usr/bin/env python3
"""Run the foundational mathematical, causal-identification, and international external-validation audits.

Writes ``results/foundational_audits.json`` and refreshes ``results/theory_witness.json`` without
needing to re-run the 40-model NUTS sampling suite.
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.foundational_audits import run_all_foundational_audits


def main() -> None:
    run_all_foundational_audits(REPO_ROOT)


if __name__ == "__main__":
    main()
