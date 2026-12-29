"""Run from an extracted copy. All analysis takes place in a new work directory."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import json

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false")
# The workflow uses draws created inside each run, never a stale external directory.
ENV.pop("LAFFER_NUTS_DRAWS_DIR", None)
ENV.setdefault("LAFFER_WORKERS", "3")
STAGES = ("all", "foundational_audits", "imf_global_validation", "final_consolidation",
          "prosperity_welfare", "jpube_phase1", "jpube_phase3", "jpube_phase4", "jpube_phase5",
          "jpube_final_global", "jpube_final_foresight", "jpube_final_partial_id",
          "jpube_final_welfare_and_checks", "jpube_submission_audit")
# The foresight stage saves summaries. The refit exports all six sets of
# paired draws consumed by robustness and productivity in the new work tree.
TARGETED = ("historical", "composition", "validation", "spending", "all_draws",
            "refit", "robustness", "productivity")


def verify():
    lines = (ROOT / "SHA256SUMS").read_text("utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        with (ROOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise SystemExit("Checksum failure for " + name)
    print(f"Verified {len(lines)} packaged files", flush=True)


def check_inputs():
    with (ROOT/"docs/rights.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["use"] != "optional"]
    bad = [r["path"] for r in rows if not (ROOT/r["path"]).is_file()
           or hashlib.sha256((ROOT/r["path"]).read_bytes()).hexdigest() != r["sha256"]]
    if bad:
        raise SystemExit("Run python restore_inputs.py --download or use --from-dir with authorized files. Missing or different inputs\n" + "\n".join(bad))
    print(f"Verified {len(rows)} analysis inputs.", flush=True)


def run(cwd, *cmd, output=None):
    print("Running", *cmd, flush=True)
    subprocess.run(cmd, cwd=cwd, env=ENV, check=True, stdout=output)


def fit(repo, panels_only):
    for name in ("scripts", "src", "tests", "data/raw"):
        shutil.copytree(ROOT/name, repo/name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("requirements.txt", "pyproject.toml", "README.md"):
        shutil.copy2(ROOT/name, repo/name)
    (repo/"results").mkdir()
    run(repo, sys.executable, "scripts/build_panel.py")
    for stage in (("jpube_phase1",) if panels_only else STAGES):
        run(repo, sys.executable, f"scripts/run_{stage}.py")
    if not panels_only:
        for stage in TARGETED:
            run(repo, sys.executable, f"scripts/targeted_{stage}.py")
        run(repo, sys.executable, "-m", "pytest", "-q")


def draw(repo, work):
    run(ROOT, sys.executable, "scripts/render_figures.py", work, "--repo", repo)
    for name in ("bounds", "mixture"):
        with (work/f"{name}.txt").open("w", encoding="utf8") as f:
            run(ROOT, sys.executable, f"scripts/check_{name}.py", repo, output=f)


def compile_pdf(work):
    for name in ("main.tex", "structure.tex", "references.bib"):
        shutil.copy2(ROOT/"paper"/name, work/name)
    for i in range(4):
        run(work, "pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "main.tex")
        if i == 0:
            run(work, "bibtex", "main")
    report = (work/"main.log").read_text("utf8", errors="replace")
    if "undefined references" in report or "undefined citations" in report:
        raise RuntimeError("Check references in main.log")

def compare(repo, panels_only=False):
    """Compare frozen panels bytewise, JSON by key and result CSVs by cell."""
    import math
    def flatten(obj, key=()):
        if isinstance(obj, dict):
            for name, item in obj.items():
                yield from flatten(item, key+(name,))
        elif isinstance(obj, list):
            for index, item in enumerate(obj):
                yield from flatten(item, key+(str(index),))
        else:
            yield key, obj
    def items(path):
        if path.suffix == ".json":
            obj = json.loads(path.read_bytes())
            excluded = json.loads((ROOT/"docs/omitted-rows.json").read_bytes())
            for key in excluded.get("results/"+path.name, []):
                node = obj
                for step in key.split("/")[:-1]:
                    node = node.get(step, {})
                last = key.split("/")[-1]
                if last in node:
                    node[last+"_count"] = len(node.pop(last))
            return dict(flatten(obj))
        cells = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.reader(f)):
                for j, value in enumerate(row):
                    if i:  # Keep header names, blanks and text exact.
                        try:
                            value = float(value)
                        except ValueError:
                            pass
                    cells[i, j] = value
        return cells
    def same(a, b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-8) or (math.isnan(a) and math.isnan(b))
        return a == b
    rows = []
    for src in sorted((ROOT/"data/processed").glob("*.*")):
        target = repo/"data/processed"/src.name
        rows.append((src.name, 1, int(not target.exists() or src.read_bytes() != target.read_bytes())))
    with (ROOT/"docs/regenerated.csv").open(encoding="utf8", newline="") as f:
        for item in csv.DictReader(f):
            if panels_only and not item["path"].startswith("data/"):
                continue
            target = repo/item["path"]
            different = not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]
            rows.append((item["path"], 1, int(different)))
    results = ROOT/"results"
    for src in sorted(results.rglob("*")):
        if src.suffix not in (".json", ".csv") or not src.is_file():
            continue
        if panels_only and not src.name.startswith("jpube_phase1"):
            continue
        name = src.relative_to(results)
        target = repo/"results"/name
        ref = items(src)
        new = items(target) if target.is_file() else {}
        n = sum(not same(ref[k], new[k]) for k in ref.keys() & new.keys()) + len(ref.keys() ^ new.keys())
        rows.append((name.as_posix(), len(ref), n))
    out = repo.parent/"comparison.csv"
    with out.open("w", encoding="utf8", newline="") as f:
        csv.writer(f).writerows([("file", "reference_items", "different_or_missing"), *rows])
    print(f"{sum(r[2] > 0 for r in rows)} files differ. See {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify", "tests", "figures", "paper", "panels", "full", "compare"))
    p.add_argument("--work", type=Path, help="New output directory. For compare use a completed full run.")
    args = p.parse_args()
    work = (args.work or Path("work-"+args.action)).resolve()
    if args.action in ("verify", "panels", "full"):
        if (ROOT/"SHA256SUMS").exists():
            verify()
        if args.action != "verify":
            check_inputs()
        else:
            print("Public package only. Run python restore_inputs.py to check refit inputs.")
    if args.action == "verify":
        return
    if args.action == "tests":
        run(ROOT, sys.executable, "-m", "pytest", "-q")
        return
    if args.action == "compare":
        if not (work/"laffer-curve/results").is_dir():
            p.error("Supply --work with the path of a completed full run")
        compare(work/"laffer-curve")
        return
    work.mkdir(exist_ok=False, parents=True)
    repo = ROOT
    if args.action in ("panels", "full"):
        repo = work/"laffer-curve"
        fit(repo, args.action == "panels")
        compare(repo, args.action == "panels")
        if args.action == "panels":
            return
    draw(repo, work)
    if args.action == "paper":
        compile_pdf(work)


if __name__ == "__main__":
    main()
