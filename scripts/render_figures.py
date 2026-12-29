"""Render the paper's eight main and ten supplementary figures from local results."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

RESULTS = (
    "econometric_audits",
    "final_consolidation",
    "jpube_final_foresight",
    "jpube_final_global",
    "jpube_final_welfare_and_checks",
    "jpube_phase1_attenuation",
    "jpube_phase3_identification",
    "jpube_phase4_partial_id",
    "jpube_phase5_welfare",
    "jpube_submission_audit",
    "theory_witness",
)
PANEL = "data/processed/causal_panel_16.csv"
FIGURES = [f"fig{i}.pdf" for i in range(1, 9)] + [f"figS{i}.pdf" for i in range(1, 11)]


def load_inputs(repo, manifest):
    """Record Git blob IDs for the exact bytes used, including the underlying panel."""
    import pandas as pd

    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["repository", "commit", "file", "git_blob_sha"])

        def read(relative):
            data = (repo / relative).read_bytes()
            header = f"blob {len(data)}\0".encode()
            digest = hashlib.sha1(header + data, usedforsecurity=False).hexdigest()
            writer.writerow(["local refreshed results", "", relative, digest])
            return data

        files = {key: json.loads(read(f"results/{key}.json")) for key in RESULTS}
        for key in ("historical/estimates", "historical/paths", "spending/all_draws",
                    "validation/predictions", "robustness/horizons"):
            files[key] = pd.read_csv(io.BytesIO(read(f"results/targeted/{key}.csv")))
        panel = None
        if (repo / PANEL).exists():
            panel = pd.read_csv(io.BytesIO(read(PANEL)))
        else:
            files["responses"] = json.loads(read("docs/figure4-responses.json"))
    return files, panel


def exact_responses(panel, files):
    """Recover the unrounded responses used by the linear programs in Figure 4."""
    import numpy as np
    from laffer_curve.jpube_phase4 import (
        AUG_CTRLS,
        compute_joint_irf_covariance,
        prepare_lp_controls,
    )

    if panel is None:
        r = files["responses"]
        responses = np.asarray(r["tax_gdp"] + r["gdp_pc"], dtype=float)
    else:
        fit = compute_joint_irf_covariance(
            prepare_lp_controls(panel),
            [("tax_total", 1.0, "tax_gdp"), ("log_y_pc", 100.0, "gdp_pc")],
            ["afg_tax_total_imp", "afg_spend_total_imp"],
            "afg_tax_total_imp",
            horizons=list(range(11)),
            control_cols=AUG_CTRLS,
            shock_year_min=1978,
            shock_year_max=2014,
            outcome_year_max=2019,
        )
        responses = np.asarray(fit["beta"], dtype=float)
    z = files["jpube_phase4_partial_id"]["analysis_5a_partial_id_lp"]
    # Phase IV reports only four decimals in its JSON file. Rounding the input
    # before solving the programs can change a bound at the reported precision.
    np.testing.assert_allclose(
        responses, z["theta_tau_hat"] + z["theta_y_hat"], atol=0.000050001, rtol=0
    )
    return responses[:11], responses[11:]


def render(repo, destination):
    if not __debug__:
        raise RuntimeError("Run without -O to enable the figures' numerical checks.")
    sys.path.insert(0, str(repo / "src"))
    from paper_figures import draw, extract_data, supplement, investment, headers, revenue, horizons

    destination.mkdir(parents=True, exist_ok=True)
    # Keep previous figures in place if a check or plot fails.
    with TemporaryDirectory(dir=destination) as tmp:
        staging = Path(tmp)
        figures = staging / "figures"
        figures.mkdir()
        files, panel = load_inputs(repo, staging / "Sources.csv")
        responses = exact_responses(panel, files)
        plots = extract_data.extract(files)
        (staging / "plot_data.json").write_text(
            json.dumps(plots, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Figure font: {draw.font}")
        draw.render(files, plots, responses, figures)
        supplement.render(plots, figures)
        investment.render(files["spending/all_draws"])
        headers.apply(figures)
        fonts = revenue.font_paths()
        revenue.render(files, figures, fonts)
        horizons.render(files["robustness/horizons"], figures / "figS9.pdf", fonts)
        for name in FIGURES:
            if not (figures / name).is_file():
                raise RuntimeError(f"Missing figure {name}")
        (destination / "figures").mkdir(exist_ok=True)
        for name in FIGURES:
            (figures / name).replace(destination / "figures" / name)
        for name in ("plot_data.json", "Sources.csv"):
            (staging / name).replace(destination / name)
    print(f"Rendered {len(FIGURES)} PDFs in {destination / 'figures'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputdir", metavar="OUTPUTDIR", type=Path, help="Destination directory")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Analysis checkout containing src, results and data/processed",
    )
    args = parser.parse_args()
    render(args.repo.resolve(), args.outputdir.resolve())


if __name__ == "__main__":
    main()
