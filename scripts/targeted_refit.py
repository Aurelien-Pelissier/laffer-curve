"""Recover paired posterior draws for the six foresight specifications."""
import json
import os
import sys
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.setdefault("LAFFER_WORKERS", "3")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from laffer_curve.jpube_final_foresight import run_priority2_foresight_and_structural

if __name__ == "__main__":
    destination = ROOT / "results/targeted/forecast_draws"
    destination.mkdir(parents=True, exist_ok=True)
    recovered = run_priority2_foresight_and_structural(ROOT, targeted_dir=destination)
    key = "part_b_structural_models_ABCD"
    release = json.loads((ROOT / "results/jpube_final_foresight.json").read_text(encoding="utf8"))
    for name, model in recovered[key].items():
        print(name, model["laffer_peaks_pct"], release[key][name]["laffer_peaks_pct"])
