"""Recover source files for local research only. Read RIGHTS.md before downloading."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import time
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"


def match(data, row):
    expected = int(row["bytes"])
    def exact(b):
        return len(b) == expected and sha256(b).hexdigest() == row["sha256"]
    if exact(data):
        return data
    if is_zipfile(BytesIO(data)):
        with ZipFile(BytesIO(data)) as z:
            for f in z.infolist():
                if f.file_size == expected or (f.filename.endswith(".txt") and f.file_size <= expected):
                    b = z.read(f)
                    if exact(b):
                        return b
                    if f.filename.endswith(".txt"):
                        b = b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                        if exact(b):
                            return b
    if row["path"].endswith((".csv", ".txt", ".R")):
        b = data.replace(b"\r\n", b"\n")
        for option in (b, b.replace(b"\n", b"\r\n")):
            if exact(option):
                return option
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-dir", type=Path, help="Authorized raw directory with original names or provider ZIPs")
    p.add_argument("--download", action="store_true", help="Try source URLs for missing external files")
    a = p.parse_args()
    with (ROOT / "docs/rights.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    missing = []
    cache = {}
    for row in rows:
        dest = ROOT / row["path"]
        if dest.is_file() and sha256(dest.read_bytes()).hexdigest() == row["sha256"]:
            continue
        reason = "missing"
        try:
            if dest.exists():
                raise ValueError("different local copy, left untouched")
            if row["release"] != "external":
                raise ValueError("extract a clean copy of the deposit")
            data = None
            url = row["url"]
            if a.from_dir:
                for rel in (dest.relative_to(RAW), dest.name, row["provider_file"], url.split("/")[-1].split("?")[0]):
                    src = a.from_dir / rel
                    if src.is_file():
                        data = match(src.read_bytes(), row)
                        if data is not None:
                            break
                        reason = "local version differs"
            if data is None and a.download:
                if url not in cache:
                    cache[url] = None
                    import requests
                    for attempt in range(3):
                        response = requests.get(url, headers={"User-Agent":"laffer-curve-research-pipeline/0.1"}, timeout=100)
                        if response.status_code not in (429, 502, 503, 504):
                            break
                        time.sleep(5 * (attempt + 1))
                    response.raise_for_status()
                    raw = response.content
                    if len(raw) > 280_000_000:
                        raise ValueError("provider file too large")
                    cache[url] = raw
                data = match(cache[url] or b"", row)
                reason = "no exact match in provider response"
            if data is not None:
                dest.parent.mkdir(exist_ok=True, parents=True)
                with dest.open("xb") as f:
                    f.write(data)
                print("Verified and restored", dest.name, flush=True)
                continue
        except Exception as exc:
            reason = str(exc)[:150]
        print(row["path"], reason, flush=True)
        missing.append(dest.name)
    if missing:
        raise SystemExit(f"{len(missing)} unresolved. See docs/rights.csv and docs/replication.md.")
    print("Verified all requested files.")


if __name__ == "__main__":
    main()
