#!/usr/bin/env python3
"""Build harmonized macroeconomic and narrative tax-shock panels from data/raw/."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.data import build_all_panels


def main() -> None:
    audit = build_all_panels(REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "processed")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
