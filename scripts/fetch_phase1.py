"""Fetch just the five inputs needed to run the revenue analysis on the saved panels."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = ("pwt110.dta", "heimberger_fiscalmacroEU.dta", "imf_datamapper_global.csv",
         "adler2024_wp24210.xlsx", "imf_gfa_2026.csv")


def get(url):
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return response.content


def datamapper():
    rows = []
    for code in ("rev", "exp", "d", "GGXWDG_NGDP"):
        data = json.loads(get("https://www.imf.org/external/datamapper/api/v1/" + code))
        for country, values in data["values"][code].items():
            if len(country) != 3 or not country.isalpha():
                continue
            for year, value in values.items():
                try:
                    y, v = int(year), float(value)
                except (ValueError, TypeError):
                    continue
                if 1970 <= y <= 2024:
                    rows.append((country, y, code, v))
    frame = pd.DataFrame(rows, columns=["iso3", "year", "indicator", "value"])
    panel = frame.pivot_table(index=["iso3", "year"], columns="indicator", values="value")
    return panel.reset_index().to_csv(index=False, lineterminator="\n").encode()


def resolve(name, source, inbox):
    target = RAW / name
    archive = inbox / source["url"].split("/")[-1]
    if target.exists():
        data = target.read_bytes()
    elif (inbox / name).is_file():
        data = (inbox / name).read_bytes()
    elif name == "imf_datamapper_global.csv":
        data = datamapper()
    elif "original_member" in source:
        buf = archive.read_bytes() if archive.is_file() else get(source["url"])
        with ZipFile(io.BytesIO(buf)) as z:
            data = z.read(source["original_member"])
    else:
        data = get(source["url"])
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError("SHA-256 differs from the paper. Existing files left untouched.")
    if not target.exists():
        with target.open("xb") as output:
            output.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, default=RAW, help="Local raw files or IMF downloads")
    args = parser.parse_args()
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    sources = {Path(row["file"]).name: row for row in manifest["sources"].values()}
    failures = 0
    for filename in FILES:
        try:
            resolve(filename, sources[filename], args.inbox)
            print("Verified", filename)
        except (OSError, ValueError, KeyError, requests.RequestException) as error:
            print(filename, error)
            failures += 1
    raise SystemExit(bool(failures))
