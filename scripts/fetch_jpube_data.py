"""Fetch targeted public datasets for the Journal of Public Economics revision:

1. OECD Global Revenue Statistics (DSD_REV_COMP_GLOBAL@DF_RSGLOBAL):
   140+ economies, general-government (S13), central (S1311), and social-security
   (S1314) tax revenue shares of GDP including pure VAT (T_5111) and major tax heads.
2. OECD Revenue Statistics 2026 release (DSD_REV_COMP_OECD@DF_RSOECD):
   OECD-38 general/central/SSC tax shares through 2025, including pure VAT (T_5111)
   and latest 2024/2025 descriptive statistics.
3. IMF WEO Macroeconomic Forecasts Panel Dataset (MFPD, Mendeley 10.17632/8dt6xpp6x4.11):
   Real-time Spring/Fall WEO GDP growth, CPI inflation, and current-account forecasts
   spanning 1990-2029 across 196 economies.
4. Extended IMF WEO Forecasts Panel Dataset (Mendeley 10.17632/259h4x738v.1):
   41 real-time Spring/Fall WEO vintages (2006-2026) across 17 macro and fiscal
   variables (GDP growth, unemployment, government revenue, expenditure, fiscal
   balance, primary balance, gross public debt).
5. World Bank WDI supplemental series:
   CPI index (FP.CPI.TOTL), GDP deflator (NY.GDP.DEFL.ZS), self-employment share
   (SL.EMP.SELF.ZS, informality proxy), urbanization (SP.URB.TOTL.IN.ZS), trade
   openness (NE.TRD.GNFS.ZS), real GDP growth (NY.GDP.MKTP.KD.ZG), and central
   government interest payments (% of revenue, GC.XPN.INTP.RV.ZS).

Raw CSV/XLSX downloads remain ignored by git; provenance and SHA-256 checksums
are saved in ``data/raw/manifest_jpube.json``.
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

OECD38 = [
    "AUS", "AUT", "BEL", "CAN", "DEU", "DNK", "ESP", "FIN",
    "FRA", "GBR", "IRL", "ITA", "JPN", "PRT", "SWE", "USA",
    "CHE", "CHL", "COL", "CRI", "CZE", "EST", "GRC", "HUN",
    "ISL", "ISR", "KOR", "LTU", "LUX", "LVA", "MEX", "NLD",
    "NOR", "NZL", "POL", "SVK", "SVN", "TUR",
]
HDR = {"User-Agent": "laffer-curve-research/2.0 (academic economics research)"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_binary(name: str, url: str, source: str, timeout: int = 180) -> dict:
    dest = RAW_DIR / name
    t0 = time.time()
    if dest.exists() and dest.stat().st_size > 1000:
        rec = {
            "file": name,
            "source": source,
            "status": "ok_cached",
            "url": url,
            "bytes": int(dest.stat().st_size),
            "sha256": _sha256(dest),
            "secs": 0.0,
        }
        if name.endswith(".csv"):
            df = pd.read_csv(dest, low_memory=False)
            rec["rows"] = int(len(df))
        return rec
    try:
        resp = requests.get(url, headers=HDR, timeout=timeout, stream=True)
        if resp.status_code != 200:
            return {
                "file": name,
                "source": source,
                "status": f"http_{resp.status_code}",
                "url": url,
                "msg": resp.text[:200],
            }
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
        rec = {
            "file": name,
            "source": source,
            "status": "ok",
            "url": url,
            "bytes": int(dest.stat().st_size),
            "sha256": _sha256(dest),
            "secs": round(time.time() - t0, 1),
        }
        if name.endswith(".csv"):
            df = pd.read_csv(dest, low_memory=False)
            rec["rows"] = int(len(df))
        return rec
    except Exception as exc:
        return {"file": name, "source": source, "status": "error", "url": url, "msg": str(exc)[:200]}


def _fetch_wdi_indicator(code: str, col_name: str, start: int = 1970, end: int = 2025) -> pd.DataFrame:
    rows = []
    page = 1
    while True:
        url = (
            f"https://api.worldbank.org/v2/country/all/indicator/{code}"
            f"?date={start}:{end}&format=json&per_page=5000&page={page}"
        )
        last_err = None
        payload = None
        for attempt in range(3):
            try:
                resp = requests.get(url, headers=HDR, timeout=35)
                resp.raise_for_status()
                payload = resp.json()
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        if payload is None:
            print(f"WARN WDI {code} page {page}: {last_err}")
            break
        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
            break
        meta, data = payload[0], payload[1]
        for rec in data:
            iso3 = rec.get("countryiso3code")
            yr = rec.get("date")
            val = rec.get("value")
            if iso3 and len(iso3) == 3 and yr is not None and val is not None:
                rows.append((iso3, int(yr), float(val)))
        if page >= int(meta.get("pages", 1)):
            break
        page += 1
    return pd.DataFrame(rows, columns=["iso3", "year", col_name])


def _download_wdi_extra() -> dict:
    name = "wdi_jpube_extra.csv"
    dest = RAW_DIR / name
    t0 = time.time()
    indicators = {
        "FP.CPI.TOTL": "wdi_cpi",
        "NY.GDP.DEFL.ZS": "wdi_gdp_defl",
        "SL.EMP.SELF.ZS": "wdi_self_emp_pct",
        "SP.URB.TOTL.IN.ZS": "wdi_urban_pct",
        "NE.TRD.GNFS.ZS": "wdi_trade_gdp",
        "NY.GDP.MKTP.KD.ZG": "wdi_gdp_growth",
        "GC.XPN.INTP.RV.ZS": "wdi_interest_pct_rev",
    }
    frames = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_fetch_wdi_indicator, code, col): col for code, col in indicators.items()}
        for fut in as_completed(futs):
            f = fut.result()
            if len(f) > 0:
                frames.append(f)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on=["iso3", "year"], how="outer")
    merged = merged.sort_values(["iso3", "year"]).reset_index(drop=True)
    merged.to_csv(dest, index=False)
    return {
        "file": name,
        "source": "World Bank WDI v2 API (FP.CPI.TOTL, NY.GDP.DEFL.ZS, SL.EMP.SELF.ZS, SP.URB.TOTL.IN.ZS, NE.TRD.GNFS.ZS, NY.GDP.MKTP.KD.ZG, GC.XPN.INTP.RV.ZS)",
        "status": "ok",
        "url": "https://api.worldbank.org/v2/country/all/indicator/*",
        "rows": int(len(merged)),
        "countries": int(merged["iso3"].nunique()),
        "bytes": int(dest.stat().st_size),
        "sha256": _sha256(dest),
        "secs": round(time.time() - t0, 1),
    }


def _download_wgi_global() -> dict:
    name = "wgi_global_goveff.csv"
    dest = RAW_DIR / name
    t0 = time.time()
    url0 = "https://api.worldbank.org/v2/country/all/indicator/GOV_WGI_GE.EST?source=3&date=1996:2024&format=json&per_page=10000&page=1"
    if dest.exists() and dest.stat().st_size > 1000:
        df = pd.read_csv(dest)
        return {
            "file": name, "source": "World Bank WGI source=3 Global Government Effectiveness (GOV_WGI_GE.EST, 1996-2024)",
            "status": "ok_cached", "url": url0, "rows": int(len(df)), "countries": int(df["iso3"].nunique()),
            "bytes": int(dest.stat().st_size), "sha256": _sha256(dest), "secs": 0.0,
        }
    js = requests.get(url0, headers=HDR, timeout=30).json()
    rows = []
    pages = int(js[0].get("pages", 1))
    for p in range(1, pages + 1):
        jp = js if p == 1 else requests.get(url0.replace("page=1", f"page={p}"), headers=HDR, timeout=30).json()
        for rec in jp[1]:
            iso, yr, val = rec.get("countryiso3code"), rec.get("date"), rec.get("value")
            if iso and len(iso) == 3 and yr and val is not None:
                rows.append((iso, int(yr), float(val)))
    df = pd.DataFrame(rows, columns=["iso3", "year", "wgi_gov_eff"]).sort_values(["iso3", "year"])
    df.to_csv(dest, index=False)
    return {
        "file": name, "source": "World Bank WGI source=3 Global Government Effectiveness (GOV_WGI_GE.EST, 1996-2024)",
        "status": "ok", "url": url0, "rows": int(len(df)), "countries": int(df["iso3"].nunique()),
        "bytes": int(dest.stat().st_size), "sha256": _sha256(dest), "secs": round(time.time() - t0, 1),
    }


def main() -> None:
    oecd_plus = "+".join(OECD38)
    jobs = [
        (
            "oecd_global_rev_stats.csv",
            "https://sdmx.oecd.org/public/rest/data/OECD.CTP.TPS,DSD_REV_COMP_GLOBAL@DF_RSGLOBAL,/"
            ".TAX_REV.S13+S1311+S1314._T+T_1100+T_1200+T_2000+T_4000+T_5000+T_5111._T.PT_B1GQ.A"
            "?startPeriod=1990&endPeriod=2025&format=csvfile",
            "OECD Global Revenue Statistics (DSD_REV_COMP_GLOBAL@DF_RSGLOBAL, 1990-2025)",
        ),
        (
            "oecd_revenue_stats_2026.csv",
            "https://sdmx.oecd.org/public/rest/data/OECD.CTP.TPS,DSD_REV_COMP_OECD@DF_RSOECD,/"
            f"{oecd_plus}.TAX_REV.S13+S1311+S1314._T+T_1000+T_1100+T_1200+T_2000+T_3000+T_4000+T_5000+T_5111+T_6000._T.PT_B1GQ.A"
            "?startPeriod=1965&endPeriod=2025&format=csvfile",
            "OECD Revenue Statistics 2026 release (DSD_REV_COMP_OECD@DF_RSOECD, 1965-2025)",
        ),
        (
            "imf_weo_mfpd_forecasts.xlsx",
            "https://data.mendeley.com/public-files/datasets/8dt6xpp6x4/files/c3a99b9b-d1f1-439a-9a7b-f701904152e6/file_downloaded",
            "IMF WEO Macroeconomic Forecasts Panel Dataset (MFPD, Mendeley 10.17632/8dt6xpp6x4.11, 1990-2029)",
        ),
        (
            "imf_weo_ext_forecasts.xlsx",
            "https://data.mendeley.com/public-files/datasets/259h4x738v/files/d74ed52b-433b-4d8f-a5a2-4f9deaa0ce22/file_downloaded",
            "Extended IMF WEO Forecasts Panel Dataset (Mendeley 10.17632/259h4x738v.1, 2006-2026, 17 macro+fiscal vars)",
        ),
    ]

    results = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_download_binary, name, url, src) for name, url, src in jobs]
        futs.append(ex.submit(_download_wdi_extra))
        futs.append(ex.submit(_download_wgi_global))
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            print(json.dumps(rec))

    results.sort(key=lambda r: r["file"])
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "downloads": results,
        "restricted_archives_audited": [
            {
                "name": "Dabla-Norris & Lima (2023) measure-level consolidation database",
                "access_status": "No public replication archive available (author request required)",
            },
            {
                "name": "IMF Tax Policy Reform Database (TPRD v4.0; Amaglobeli, Crispolti & Sheng 2022)",
                "access_status": "Institutional/portal access required; no direct open download",
            },
            {
                "name": "Cloyne (2013) UK & Romer-Romer (2010) AEA archives",
                "access_status": "Hosted on aeaweb.org behind automated-request restrictions; US narrative shocks included via Ramey (2016) replication file",
            },
            {
                "name": "EUROMOD microsimulation model",
                "access_status": "Requires JRC/Eurostat EU-SILC microdata license; distributional incidence analyzed via OECD EGDNA + economic incidence sensitivity",
            },
        ],
    }
    manifest_path = RAW_DIR / "manifest_jpube.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
