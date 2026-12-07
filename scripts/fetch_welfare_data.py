"""Fetch targeted OECD SDMX and World Bank WDI/WGI welfare, household-prosperity,
distributional, social-expenditure, and public/private capital-stock datasets
into ``data/raw/``.

All raw CSV downloads stay excluded from Git (``.gitignore``); checksums and exact
URLs are persisted in ``data/raw/manifest_welfare.json``.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

CORE16 = [
    "AUS", "AUT", "BEL", "CAN", "DEU", "DNK", "ESP", "FIN",
    "FRA", "GBR", "IRL", "ITA", "JPN", "PRT", "SWE", "USA",
]
OECD38 = CORE16 + [
    "CHE", "CHL", "COL", "CRI", "CZE", "EST", "GRC", "HUN",
    "ISL", "ISR", "KOR", "LTU", "LUX", "LVA", "MEX", "NLD",
    "NOR", "NZL", "POL", "SVK", "SVN", "TUR",
]
CORE_PLUS = "+".join(CORE16)
OECD_PLUS = "+".join(OECD38)
HDR = {"User-Agent": "laffer-curve-research/1.0 (academic macro analysis)"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_oecd(name: str, flow: str, key: str, start: str, end: str, timeout: int = 90) -> dict:
    dest = RAW_DIR / name
    url = (
        f"https://sdmx.oecd.org/public/rest/data/{flow}/{key}"
        f"?startPeriod={start}&endPeriod={end}&format=csvfile"
    )
    t0 = time.time()
    try:
        resp = requests.get(url, headers=HDR, timeout=timeout)
        if resp.status_code != 200:
            return {"file": name, "status": f"http_{resp.status_code}", "url": url, "msg": resp.text[:160]}
        dest.write_bytes(resp.content)
        df = pd.read_csv(io.BytesIO(resp.content), low_memory=False)
        return {
            "file": name,
            "status": "ok",
            "url": url,
            "rows": int(len(df)),
            "bytes": int(dest.stat().st_size),
            "sha256": _sha256(dest),
            "secs": round(time.time() - t0, 1),
        }
    except Exception as exc:
        return {"file": name, "status": "error", "url": url, "msg": str(exc)[:180]}


def main() -> None:
    jobs = [
        # 1. OECD Income Distribution Database (market/disposable Gini, poverty, S80/S20, median income)
        (
            "oecd_idd_inequality.csv",
            "OECD.WISE.INE,DSD_WISE_IDD@DF_IDD,1.0",
            f"{OECD_PLUS}.A.INC_DISP_GINI+INC_MRKT_GINI+INC_GROSS_GINI+PR_INC_DISP_50+S80_S20+P90_P10+P90_P50+P50_P10+INC_DISP_MEDIAN+INC_DISP_MEAN..._T.METH2012+METH2011.D_CUR.",
            "1975", "2024",
        ),
        # 2. OECD Distributional National Accounts: Income, taxes, cash transfers & STIK (health GF07, educ GF09!) by quintile QG1..QG5
        (
            "oecd_egdna_income_quintiles.csv",
            "OECD.SDD.NAD,DSD_EGDNA_INC_INC@DF_INC_INC,1.0",
            f"A.{OECD_PLUS}..._Z..XDC_CU+XDC.QG1+QG2+QG3+QG4+QG5+_T._Z._Z._Z._Z._Z._Z",
            "2008", "2024",
        ),
        # 3. OECD Distributional National Accounts: Consumption (P31, D63, P41 actual individual consumption!) by quintile QG1..QG5
        (
            "oecd_egdna_cons_quintiles.csv",
            "OECD.SDD.NAD,DSD_EGDNA_CONS_INC@DF_CONS_INC,1.0",
            f"A.{OECD_PLUS}.D63+P31DC+P31NC+P41._Z._T+_Z.XDC_CU+XDC.V.N.QG1+QG2+QG3+QG4+QG5+_T._Z._Z._Z._Z._Z._Z._Z",
            "2008", "2024",
        ),
        # 4. OECD Social Expenditure Database (public ES10 cash C / in-kind K / total _T as % GDP)
        (
            "oecd_socx_agg.csv",
            "OECD.ELS.SPD,DSD_SOCX_AGG@DF_SOCX_AGG,1.0",
            f"{OECD_PLUS}.A.SOCX.PT_B1GQ.ES10.C+K+_T..",
            "1980", "2024",
        ),
        # 5. OECD Annual Sector Accounts Table 14 (Household S1M/S14 & Gov S13 & Total S1: B6G, B7G, D63, P31, P41, P51G, B1GQ!)
        (
            "oecd_nasec_hh_gov.csv",
            "OECD.SDD.NAD,DSD_NASEC10@DF_TABLE14,1.1",
            f"A.{OECD_PLUS}.S1M+S14+S13+S1...B6G+B6N+B7G+B7N+D63+P31+P41+P51G+B1GQ._Z+N11G._Z.XDC..V+L.N.",
            "1970", "2024",
        ),
        # 6. OECD Annual Balance Sheets Table 9B (public S13 vs total S1 fixed capital stocks N11N/N112N)
        (
            "oecd_nasec_capital_stocks.csv",
            "OECD.SDD.NAD,DSD_NASEC10@DF_TABLE9B,1.1",
            f"A.{OECD_PLUS}.S13+S1..._Z.N11N+N112N._Z.XDC..V.N.",
            "1970", "2024",
        ),
        # 7. OECD National Accounts at a Glance Chapter 5: Households (real disposable & adjusted disposable income!)
        (
            "oecd_na_hh_dash.csv",
            "OECD.SDD.NAD,DSD_NAAG@DF_NAAG_V,1.0",
            f"A.{OECD_PLUS}...",
            "1970", "2024",
        ),
    ]
    results = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_download_oecd, *j): j[0] for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  {res['file']:34s}: {res['status']}  rows={res.get('rows','-')}  bytes={res.get('bytes','-')}  ({res.get('secs','-')}s) {res.get('msg','')[:90]}")

    for wname, src in [
        ("wdi_welfare_governance.csv", "World Bank WDI API v2 (17 indicators, OECD-38, 1970-2024)"),
        ("wgi_governance.csv", "World Bank WGI API v2 source=3 (5 indicators, OECD-38, 1996-2024)"),
    ]:
        wp = RAW_DIR / wname
        if wp.exists():
            df_w = pd.read_csv(wp)
            results.append({
                "file": wname,
                "status": "ok",
                "source": src,
                "rows": int(len(df_w)),
                "bytes": int(wp.stat().st_size),
                "sha256": _sha256(wp),
            })

    manifest_p = RAW_DIR / "manifest_welfare.json"
    manifest_p.write_text(json.dumps({
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": sorted(results, key=lambda r: r["file"]),
    }, indent=2))
    print(f"Saved {manifest_p}")


if __name__ == "__main__":
    main()
