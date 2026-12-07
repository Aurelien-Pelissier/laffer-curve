#!/usr/bin/env python3
"""Fetch real public macroeconomic and narrative tax-reform datasets.

All downloads are cached under ``data/raw/`` and recorded with SHA-256 checksums,
byte sizes, timestamps, and canonical citations in ``data/raw/manifest.json``.

Sources:
  1. Penn World Table 11.0 (DataverseNL, DOI: 10.34894/FABVLR)
  2. OECD Revenue Statistics (SDMX DF_RSOECD, 1965-2024)
  3. OECD Statutory Corporate Income Tax Rates (SDMX DF_CIT)
  4. OECD Combined Average Personal Income Tax & SSC (SDMX DF_PIT_AV_COMB)
  5. OECD Main Science and Technology Indicators (SDMX DF_MSTI, 1981-2024)
  6. OECD Government Expenditure by Function - COFOG (SDMX DF_TABLE11)
  7. IMF DataMapper API (WEO & Public Finances in Modern History)
  8. World Bank World Development Indicators (WDI API v2)
  9. Alesina, Favero & Giavazzi (2019) Narrative Fiscal Adjustment Plans
     (via Gale, Berlin & Thorpe 2025 replication archive, Harvard Dataverse
      DOI: 10.7910/DVN/J104NQ)
 10. Ramey (2016) / Romer & Romer (2010) U.S. Quarterly Narrative Tax Shocks
     (via kvasilopoulos/econdata CSV mirror)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import zipfile

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"

# 38 OECD member ISO-3 codes (plus core 16 narrative countries highlighted)
OECD_38 = [
    "AUS", "AUT", "BEL", "CAN", "CHL", "COL", "CRI", "CZE", "DNK", "EST",
    "FIN", "FRA", "DEU", "GRC", "HUN", "ISL", "IRL", "ISR", "ITA", "JPN",
    "KOR", "LVA", "LTU", "LUX", "MEX", "NLD", "NZL", "NOR", "POL", "PRT",
    "SVK", "SVN", "ESP", "SWE", "CHE", "TUR", "GBR", "USA",
]

CORE_16_AFG = [
    "AUS", "AUT", "BEL", "CAN", "DNK", "FIN", "FRA", "DEU",
    "IRL", "ITA", "JPN", "PRT", "ESP", "SWE", "GBR", "USA",
]

USER_AGENT = "laffer-curve-research-pipeline/0.1 (https://github.com/Aurelien-Pelissier/laffer-curve)"

WB_INDICATORS = {
    "wb_rd_pct_gdp": "GB.XPD.RSDV.GD.ZS",
    "wb_patents_res": "IP.PAT.RESD",
    "wb_patents_nres": "IP.PAT.NRES",
    "wb_old_dep_ratio": "SP.POP.DPND.OL",
    "wb_trade_pct_gdp": "NE.TRD.GNFS.ZS",
    "wb_inflation_cpi": "FP.CPI.TOTL.ZG",
    "wb_unemployment": "SL.UEM.TOTL.ZS",
    "wb_pop_total": "SP.POP.TOTL",
    "wb_gdp_pc_const": "NY.GDP.PCAP.KD",
}

IMF_INDICATORS = [
    "GGXWDG_NGDP",  # General government gross debt (% GDP, WEO)
    "d",            # Gross public debt (% GDP, Public Finances in Modern History)
    "rev",          # Government revenue (% GDP, PFMH)
    "exp",          # Government expenditure (% GDP, PFMH)
    "prim_exp",     # Primary expenditure (% GDP, PFMH)
    "ie",           # Interest paid on public debt (% GDP, PFMH)
    "pb",           # Primary balance (% GDP, PFMH)
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    *,
    force: bool = False,
    timeout: int = 120,
    retries: int = 3,
    headers: dict[str, str] | None = None,
) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [cached] {dest.name} ({dest.stat().st_size:,} bytes)")
        return {
            "file": str(dest.relative_to(REPO_ROOT)),
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }

    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(f"  [fetch {attempt}/{retries}] {dest.name} ...")
            with session.get(url, headers=req_headers, timeout=timeout, stream=True) as resp:
                resp.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dest)
            size = dest.stat().st_size
            print(f"  [ok] {dest.name} ({size:,} bytes)")
            return {
                "file": str(dest.relative_to(REPO_ROOT)),
                "url": url,
                "bytes": size,
                "sha256": sha256_file(dest),
                "fetched_utc": datetime.now(timezone.utc).isoformat(),
                "status": "downloaded",
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"  [warn] attempt {attempt} failed for {dest.name}: {exc}")
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to download {dest.name} from {url}: {last_err}")


def fetch_world_bank(session: requests.Session, dest: Path, force: bool = False) -> dict:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [cached] {dest.name} ({dest.stat().st_size:,} bytes)")
        return {
            "file": str(dest.relative_to(REPO_ROOT)),
            "url": "https://api.worldbank.org/v2/country/{iso3}/indicator/{code}?format=json",
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }

    countries = ";".join(OECD_38)
    rows: list[dict] = []
    urls_used: dict[str, str] = {}
    for col, code in WB_INDICATORS.items():
        url = (
            f"https://api.worldbank.org/v2/country/{countries}/indicator/{code}"
            "?date=1960:2024&format=json&per_page=20000"
        )
        urls_used[col] = url
        print(f"  [fetch] WB {code} ({col}) ...")
        resp = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
            print(f"  [warn] Empty payload for {code}")
            continue
        meta = payload[0]
        records = list(payload[1])
        pages = int(meta.get("pages", 1))
        for p in range(2, pages + 1):
            r2 = session.get(url + f"&page={p}", headers={"User-Agent": USER_AGENT}, timeout=60)
            r2.raise_for_status()
            pl2 = r2.json()
            if isinstance(pl2, list) and len(pl2) >= 2 and pl2[1]:
                records.extend(pl2[1])
        for rec in records:
            val = rec.get("value")
            if val is not None:
                rows.append({
                    "iso3": rec["countryiso3code"],
                    "year": int(rec["date"]),
                    "indicator": col,
                    "wb_code": code,
                    "value": float(val),
                })

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(dest, index=False)
    print(f"  [ok] {dest.name} ({len(df):,} observations)")
    return {
        "file": str(dest.relative_to(REPO_ROOT)),
        "urls": urls_used,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "n_rows": len(df),
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "status": "downloaded",
    }


def fetch_imf_datamapper(session: requests.Session, dest: Path, force: bool = False) -> dict:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [cached] {dest.name} ({dest.stat().st_size:,} bytes)")
        return {
            "file": str(dest.relative_to(REPO_ROOT)),
            "url": "https://www.imf.org/external/datamapper/api/v1/{indicator}",
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }

    oecd_set = set(OECD_38)
    rows: list[dict] = []
    urls_used: dict[str, str] = {}
    for code in IMF_INDICATORS:
        url = f"https://www.imf.org/external/datamapper/api/v1/{code}"
        urls_used[code] = url
        print(f"  [fetch] IMF DataMapper {code} ...")
        resp = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        values = payload.get("values", {}).get(code, {})
        for iso3, year_map in values.items():
            if iso3 not in oecd_set:
                continue
            for yr, val in year_map.items():
                if val is not None and yr.isdigit():
                    y = int(yr)
                    if 1950 <= y <= 2025:
                        rows.append({
                            "iso3": iso3,
                            "year": y,
                            "indicator": f"imf_{code}",
                            "value": float(val),
                        })

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(dest, index=False)
    print(f"  [ok] {dest.name} ({len(df):,} observations)")
    return {
        "file": str(dest.relative_to(REPO_ROOT)),
        "urls": urls_used,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "n_rows": len(df),
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "status": "downloaded",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    oecd_plus = "+".join(OECD_38)

    manifest: dict[str, dict] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {},
    }

    print("1. Penn World Table 11.0 (DataverseNL, DOI: 10.34894/FABVLR)")
    manifest["sources"]["pwt110"] = download_file(
        session,
        "https://dataverse.nl/api/access/datafile/554030",
        RAW_DIR / "pwt110.dta",
        force=args.force,
    )
    manifest["sources"]["pwt110"]["citation"] = (
        "Feenstra, Inklaar & Timmer (2015), AER; Penn World Table version 11.0, DOI:10.34894/FABVLR"
    )

    print("2. OECD Revenue Statistics (DF_RSOECD, general govt S13, % GDP)")
    rev_cats = "_T+T_1000+T_1100+T_1200+T_2000+T_3000+T_4000+T_5000+T_6000"
    manifest["sources"]["oecd_revenue"] = download_file(
        session,
        (
            "https://sdmx.oecd.org/public/rest/data/"
            f"OECD.CTP.TPS,DSD_REV_COMP_OECD@DF_RSOECD,/{oecd_plus}.TAX_REV.S13.{rev_cats}._T.PT_B1GQ.A"
            "?startPeriod=1960&endPeriod=2024&format=csvfile"
        ),
        RAW_DIR / "oecd_revenue_stats.csv",
        force=args.force,
    )

    print("3. OECD Statutory Corporate Income Tax Rates (DF_CIT)")
    manifest["sources"]["oecd_cit"] = download_file(
        session,
        (
            "https://sdmx.oecd.org/public/rest/data/"
            f"OECD.CTP.TPS,DSD_TAX_CIT@DF_CIT,/{oecd_plus}.A.CIT_C+CIT_CG.ST.PT_INC_TAX.S13+S1311._Z._Z._Z"
            "?startPeriod=1980&endPeriod=2025&format=csvfile"
        ),
        RAW_DIR / "oecd_statutory_cit.csv",
        force=args.force,
    )

    print("4. OECD Average Combined Personal Income Tax & SSC (DF_PIT_AV_COMB)")
    manifest["sources"]["oecd_pit"] = download_file(
        session,
        (
            "https://sdmx.oecd.org/public/rest/data/"
            f"OECD.CTP.TPS,DSD_TAX_PIT@DF_PIT_AV_COMB,/{oecd_plus}.A.AVG_R.PIT_EESSC.PT_WG_EARN_G.S13._Z.S_C0.AW100+AW167._Z._Z._Z"
            "?startPeriod=1990&endPeriod=2024&format=csvfile"
        ),
        RAW_DIR / "oecd_avg_pit.csv",
        force=args.force,
    )

    print("4b. OECD Marginal Combined Personal Income Tax & SSC (DF_PIT_MR, AW100)")
    manifest["sources"]["oecd_pit_marginal"] = download_file(
        session,
        (
            "https://sdmx.oecd.org/public/rest/data/"
            "OECD.CTP.TPS,DSD_TAX_PIT@DF_PIT_MR,1.0/.A.MR_R.PIT_EESSC+PIT.PT_WG_EARN_G.S13..S_C0.AW100._Z._Z._Z"
            "?startPeriod=1981&endPeriod=2024&dimensionAtObservation=AllDimensions"
        ),
        RAW_DIR / "oecd_marg_pit.csv",
        force=args.force,
        headers={"Accept": "text/csv"},
    )

    print("4c. OECD Top Statutory PIT & SSC Rates (DF_PIT_TOP_EARN_THRESH)")
    manifest["sources"]["oecd_pit_top"] = download_file(
        session,
        (
            "https://sdmx.oecd.org/public/rest/data/"
            "OECD.CTP.TPS,DSD_TAX_PIT@DF_PIT_TOP_EARN_THRESH,1.0/.A._Z.TS_PIT+PIT_SSC_R_TH.PT_WG_EARN_G.S13._Z._Z._Z._Z._Z._Z"
            "?startPeriod=1981&endPeriod=2024&dimensionAtObservation=AllDimensions"
        ),
        RAW_DIR / "oecd_top_pit.csv",
        force=args.force,
        headers={"Accept": "text/csv"},
    )

    print("5. OECD Main Science & Technology Indicators (DF_MSTI, R&D % GDP)")
    manifest["sources"]["oecd_msti"] = download_file(
        session,
        (
            "https://sdmx.oecd.org/public/rest/data/"
            f"OECD.STI.STP,DSD_MSTI@DF_MSTI,/{oecd_plus}.A.G+B+H+GV+G_FG+G_FB.PT_B1GQ.._Z"
            "?startPeriod=1980&endPeriod=2024&format=csvfile"
        ),
        RAW_DIR / "oecd_msti_rd.csv",
        force=args.force,
    )

    print("6. OECD COFOG Government Expenditure by Function (DF_TABLE11, XDC)")
    cofog_funcs = "_T+GF01+GF02+GF03+GF04+GF05+GF06+GF07+GF08+GF09+GF10"
    manifest["sources"]["oecd_cofog"] = download_file(
        session,
        (
            "https://sdmx.oecd.org/public/rest/data/"
            f"OECD.SDD.NAD,DSD_NASEC10@DF_TABLE11,/A.{oecd_plus}.S13..D.OTE+P51G..{cofog_funcs}.XDC.S.V.N.T1100"
            "?startPeriod=1970&endPeriod=2024&format=csvfile"
        ),
        RAW_DIR / "oecd_cofog_spending.csv",
        force=args.force,
    )

    print("7. IMF DataMapper API (WEO & Public Finances in Modern History)")
    manifest["sources"]["imf_datamapper"] = fetch_imf_datamapper(
        session, RAW_DIR / "imf_fiscal.csv", force=args.force
    )

    print("8. World Bank WDI API (innovation, demographics, macro controls)")
    manifest["sources"]["world_bank_wdi"] = fetch_world_bank(
        session, RAW_DIR / "world_bank_wdi.csv", force=args.force
    )

    print("9. Alesina, Favero & Giavazzi (2019) Narrative Fiscal Plans (DOI: 10.7910/DVN/J104NQ)")
    afg_zip = RAW_DIR / "afg2019_replication_package.zip"
    manifest["sources"]["afg2019_narrative"] = download_file(
        session,
        "https://dataverse.harvard.edu/api/access/datafile/12053905",
        afg_zip,
        force=args.force,
    )
    afg_dir = RAW_DIR / "afg2019"
    afg_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(afg_zip, "r") as zf:
        for member in zf.namelist():
            if member.endswith((".xlsx", ".csv", ".txt", ".R")) and "__MACOSX" not in member:
                target = afg_dir / Path(member).name
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
    manifest["sources"]["afg2019_narrative"]["extracted"] = sorted(
        p.name for p in afg_dir.iterdir() if p.is_file()
    )

    print("10. Ramey (2016) / Romer & Romer (2010) U.S. Quarterly Narrative Tax Shocks")
    manifest["sources"]["ramey2016_us_tax"] = download_file(
        session,
        "https://raw.githubusercontent.com/kvasilopoulos/econdata/master/docs/data/r2016_tax.csv",
        RAW_DIR / "ramey2016_us_tax.csv",
        force=args.force,
    )

    print("11. Heimberger & Matzner (2026) Extended IMF Action-Based Consolidation Panel (optional robustness)")
    try:
        manifest["sources"]["imf_action_based_ext"] = download_file(
            session,
            "https://raw.githubusercontent.com/heimbergecon/conspolitical/main/Version%20July%202026%20Final/data/Data_PoliticalStability_Consolidation.dta",
            RAW_DIR / "imf_consolidation_ext.dta",
            force=args.force,
            retries=2,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [info] Optional robustness dataset skipped: {exc}")

    print("12. Tax Foundation Historical Statutory Corporate Tax Rates (1980-2023)")
    manifest["sources"]["taxfoundation_cit_hist"] = download_file(
        session,
        "https://raw.githubusercontent.com/TaxFoundation/worldwide-corporate-tax-rates/master/final_data/final_data_long.csv",
        RAW_DIR / "taxfoundation_cit_hist.csv",
        force=args.force,
    )
    manifest["sources"]["taxfoundation_cit_hist"]["citation"] = (
        "Tax Foundation (2023), Corporate Tax Rates Around the World, 1980-2023 (GitHub: TaxFoundation/worldwide-corporate-tax-rates)"
    )

    print("13. Mertens & Ravn (2013, AER) U.S. Quarterly Personal & Corporate Narrative Tax Shocks (1950Q1-2006Q4)")
    manifest["sources"]["mertens_ravn_2013"] = download_file(
        session,
        "https://raw.githubusercontent.com/kvasilopoulos/econdata/master/docs/data/mr2013.csv",
        RAW_DIR / "mr2013_us_pcit.csv",
        force=args.force,
    )
    manifest["sources"]["mertens_ravn_2013"]["citation"] = (
        "Mertens & Ravn (2013), AER 103(4): 1212-1247, DOI:10.1257/aer.103.4.1212"
    )

    print("14. Mertens & Montiel Olea (2018, QJE) U.S. Annual Marginal-Rate vs. Base Narrative Tax Shocks (1946-2012)")
    manifest["sources"]["mertens_montiel_olea_2018"] = download_file(
        session,
        "https://raw.githubusercontent.com/kvasilopoulos/econdata/master/docs/data/mmo2018.csv",
        RAW_DIR / "mmo2018_us_mtr.csv",
        force=args.force,
    )
    manifest["sources"]["mertens_montiel_olea_2018"]["citation"] = (
        "Mertens & Montiel Olea (2018), QJE 133(4): 1803-1884, DOI:10.1093/qje/qjy008"
    )

    print("15. Gunter, Riera-Crichton, Vegh & Vuletin (2021, JIE) Global Narrative VAT Dataset (53 countries, 1970Q1-2014Q4)")
    g_dta = RAW_DIR / "gunter2021_vat.dta"
    if not g_dta.exists() or args.force:
        g_zip = RAW_DIR / "gunter2021_replication.zip"
        download_file(
            session,
            "https://drive.google.com/uc?export=download&id=1emMIQ6OlB0eZlvSYWlPlXGBoaCC_W4Qo",
            g_zip,
            force=args.force,
        )
        with zipfile.ZipFile(g_zip) as zf:
            g_dta.write_bytes(zf.read("Replication files/STATA_JIE_MAIN.dta"))
        g_status = "downloaded"
    else:
        g_status = "cached"
    manifest["sources"]["gunter_2021_global_vat"] = {
        "file": str(g_dta.relative_to(REPO_ROOT)),
        "url": "https://drive.google.com/uc?export=download&id=1emMIQ6OlB0eZlvSYWlPlXGBoaCC_W4Qo",
        "bytes": g_dta.stat().st_size,
        "sha256": sha256_file(g_dta),
        "status": g_status,
        "citation": "Gunter, Riera-Crichton, Vegh & Vuletin (2021), JIE 131: 103450, DOI:10.1016/j.jinteco.2021.103450 (author site: guillermovuletin.com/research)",
    }

    print("16. Vegh & Vuletin (2015, AEJ:EP) Updated Global Statutory Tax Rate Panel (76 countries, 1960-2023)")
    manifest["sources"]["vegh_vuletin_taxrates"] = download_file(
        session,
        "https://docs.google.com/spreadsheets/d/1KLgAnvtSR_bOtWr4jluvTrQ0OOGj07rM/export?format=xlsx",
        RAW_DIR / "vegh_vuletin_taxrates.xlsx",
        force=args.force,
    )
    manifest["sources"]["vegh_vuletin_taxrates"]["citation"] = (
        "Vegh & Vuletin (2015), AEJ: Economic Policy 7(3): 327-370, DOI:10.1257/pol.20120218 (updated through 2023 at guillermovuletin.com/datasets)"
    )

    print("17. Heimberger & Matzner (2026) 12-EU Consolidation Panel incl. Netherlands TAX/SPEND (1980-2019)")
    try:
        manifest["sources"]["heimberger_fiscalmacro_eu"] = download_file(
            session,
            "https://raw.githubusercontent.com/heimbergecon/fiscalmacroEU/main/Replication%20V3/data/data_select.dta",
            RAW_DIR / "heimberger_fiscalmacroEU.dta",
            force=args.force,
            retries=2,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [info] Optional EU panel skipped: {exc}")

    # 18. Global IMF DataMapper general-government fiscal series (219 economies, 1970-2024)
    g_imf = RAW_DIR / "imf_datamapper_global.csv"
    if not g_imf.exists() or args.force:
        import pandas as pd
        g_rows = []
        for code in ("rev", "exp", "d", "GGXWDG_NGDP"):
            resp = session.get(f"https://www.imf.org/external/datamapper/api/v1/{code}", timeout=30)
            if resp.status_code == 200:
                for iso3, ydict in resp.json().get("values", {}).get(code, {}).items():
                    if len(iso3) == 3 and iso3.isalpha():
                        for ys, v in ydict.items():
                            try:
                                y_i, v_f = int(ys), float(v)
                            except (TypeError, ValueError):
                                continue
                            if 1970 <= y_i <= 2024:
                                g_rows.append({"iso3": iso3, "year": y_i, "indicator": code, "value": v_f})
        if g_rows:
            pd.DataFrame(g_rows).pivot_table(
                index=["iso3", "year"], columns="indicator", values="value", aggfunc="first"
            ).reset_index().to_csv(g_imf, index=False)
    if g_imf.exists():
        manifest["sources"]["imf_datamapper_global"] = {
            "file": str(g_imf.relative_to(REPO_ROOT)),
            "url": "https://www.imf.org/external/datamapper/api/v1/{rev,exp,d,GGXWDG_NGDP}",
            "bytes": g_imf.stat().st_size,
            "sha256": sha256_file(g_imf),
            "status": "cached_or_downloaded",
            "citation": "IMF DataMapper API global general-government fiscal panel (219 economies, 1970-2024)",
        }

    # 18b. Global World Bank WDI pure tax revenue & natural-resource rents (1970-2023)
    g_wdi = RAW_DIR / "wdi_global_tax_and_rents.csv"
    if not g_wdi.exists() or args.force:
        import pandas as pd
        w_rows = []
        for code, col in [
            ("GC.TAX.TOTL.GD.ZS", "wdi_tax_gdp"),
            ("GC.REV.XGRT.GD.ZS", "wdi_rev_exgrants_gdp"),
            ("NY.GDP.TOTL.RT.ZS", "wdi_natres_rents_gdp"),
        ]:
            resp = session.get(
                f"https://api.worldbank.org/v2/country/all/indicator/{code}?date=1970:2023&format=json&per_page=20000",
                timeout=45,
            )
            if resp.status_code == 200:
                for rec in resp.json()[1]:
                    iso, val, yr = rec.get("countryiso3code"), rec.get("value"), rec.get("date")
                    if iso and len(iso) == 3 and val is not None:
                        w_rows.append({"iso3": iso, "year": int(yr), "ind": col, "val": float(val)})
        if w_rows:
            pd.DataFrame(w_rows).pivot_table(
                index=["iso3", "year"], columns="ind", values="val", aggfunc="first"
            ).reset_index().to_csv(g_wdi, index=False)
    if g_wdi.exists():
        manifest["sources"]["wdi_global_tax_and_rents"] = {
            "file": str(g_wdi.relative_to(REPO_ROOT)),
            "url": "https://api.worldbank.org/v2/country/all/indicator/{GC.TAX.TOTL.GD.ZS,GC.REV.XGRT.GD.ZS,NY.GDP.TOTL.RT.ZS}",
            "bytes": g_wdi.stat().st_size,
            "sha256": sha256_file(g_wdi),
            "status": "cached_or_downloaded",
            "citation": "World Bank WDI API v2 global central-government tax revenue & natural-resource rents (% GDP, 1970-2023)",
        }

    # 19-20. Official IMF working-paper archives (browser-downloaded if portal returns HTTP 403/405):
    # - Adler, Allen, Ganelli & Leigh (2024, WP/24/210, 17 OECD + 14 LAC):
    #   https://www.imf.org/-/media/files/publications/wp/2024/datasets/wp24210.zip
    # - IMF Global Fiscal Actions (WP/26/221, Ahir et al. Oct 2026, 142 countries):
    #   https://data.imf.org/-/media/GFA/GFApubcsv.zip & https://data.imf.org/-/media/GFA/gfa_codebook.xlsx
    for key, fname, url, cite in [
        (
            "adler_2024_wp24210",
            "adler2024_wp24210.xlsx",
            "https://www.imf.org/-/media/files/publications/wp/2024/datasets/wp24210.zip",
            "Adler, Allen, Ganelli & Leigh (2024), IMF Working Paper WP/24/210 (17 OECD + 14 LAC)",
        ),
        (
            "imf_gfa_2026",
            "imf_gfa_2026.csv",
            "https://data.imf.org/-/media/GFA/GFApubcsv.zip",
            "Ahir et al. (Oct 2026), The Global Fiscal Actions (GFA) Dataset, IMF Working Paper WP/26/221",
        ),
        (
            "imf_gfa_2026_codebook",
            "gfa_codebook.xlsx",
            "https://data.imf.org/-/media/GFA/gfa_codebook.xlsx",
            "IMF Global Fiscal Actions (GFA) official codebook (49 fields)",
        ),
    ]:
        fpath = RAW_DIR / fname
        if fpath.exists():
            manifest["sources"][key] = {
                "file": str(fpath.relative_to(REPO_ROOT)),
                "url": url,
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
                "status": "browser_downloaded_verified",
                "citation": cite,
            }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nManifest written to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
