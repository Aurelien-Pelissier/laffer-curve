#!/usr/bin/env python3
"""Run expanded IMF WP/24/210 (31 countries) & IMF GFA WP/26/221 (142 countries) external validations."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.imf_global_validation import run_all_imf_global_validation


def main() -> None:
    run_all_imf_global_validation(REPO_ROOT)


if __name__ == "__main__":
    main()
