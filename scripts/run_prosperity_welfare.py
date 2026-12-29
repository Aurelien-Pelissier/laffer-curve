"""Run the complete empirically grounded Prosperity, MVPF, and Social Welfare suite."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from laffer_curve.prosperity_welfare import run_full_prosperity_welfare_suite  # noqa: E402


def _check_finite(obj: object, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path}={obj}")
    return bad


def main() -> None:
    t0 = time.time()
    payload = run_full_prosperity_welfare_suite()
    bad = _check_finite(payload)
    if bad:
        raise RuntimeError(f"Non-finite entries in prosperity_welfare.json: {bad[:10]}")
    print(f"DONE in {time.time() - t0:.1f}s — zero non-finite entries verified!")


if __name__ == "__main__":
    main()
