"""Standalone figures for the targeted analyses. Does not write to paper/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "targeted"
OUT = ROOT / "figures"
NAVY, TEAL, RUST, GRAY = "#173957", "#008477", "#BC5429", "#596776"
STYLES = [(NAVY, "-", "o"), (TEAL, "--", "s"), (RUST, ":", "^")]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.right": False,
    "axes.spines.top": False, "axes.spines.left": False, "axes.edgecolor": "#A5B2BC",
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.titlecolor": NAVY, "text.color": NAVY,
    "axes.labelcolor": GRAY, "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
    "axes.axisbelow": True, "grid.linewidth": 0.6, "grid.color": "#DDE4E8",
    "legend.frameon": False,
})


def save(fig, stem):
    OUT.mkdir(exist_ok=True, parents=True)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=150, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def header(fig, title, subtitle):
    fig.text(.055, .962, title, weight="bold", fontsize=15, va="top")
    fig.text(.055, .902, subtitle, color=GRAY, fontsize=10, va="top")


def spending():
    df = pd.read_csv(ROOT / "spending/all_draws.csv")
    df = df.query("horizon == 30 and productivity == 'calibrated'")
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.1))
    fig.subplots_adjust(left=.09, right=.965, top=.74, bottom=.17, hspace=.55, wspace=.27)
    header(fig, "Investing the proceeds of a permanent tax increase",
           "Tax burden rises from 36% to 37% of GDP. Each line shows when new capital starts producing output.")
    panels = [
        ("pv_receipts_median", "A   Additional tax receipts", "Present value, % of initial GDP", (0, 6.25)),
        ("pv_net_median", "B   Receipts after investment costs", "Present value, % of initial GDP", (-1.2, .9)),
        ("gdp_pct_of_trend_median", "C   Cumulative output change", "% of cumulative baseline GDP", (-3, 0)),
        ("p_covered_at_h_given_invested", "D   Investment costs recovered", "% of investing draws covered at year 30", (0, 55)),
    ]
    for ax, (key, title, units, limits) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=11, weight="bold", loc="left", pad=21)
        ax.text(0, 1.04, units, transform=ax.transAxes, color=GRAY, fontsize=9)
        ax.grid(axis="y")
        if limits[0] < 0 < limits[1]:
            ax.axhline(0, lw=1, color="#91A1AD")
        for delay, (color, line, mark) in zip([0, 2, 5], STYLES):
            d = df.loc[df.delay == delay].sort_values("share")
            ax.plot(100 * d.share, d[key] * (100 if key.startswith("p_") else 1),
                    marker=mark, ms=5, color=color, ls=line, lw=2,
                    label="Immediate" if delay == 0 else f"{delay}-year delay")
        ax.set(xticks=[0, 25, 50, 75, 100], xlim=(-4, 104), ylim=limits)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", ncol=3, bbox_to_anchor=(.045, .87))
    fig.text(.525, .098, "Share of positive additional receipts invested", ha="center", weight="bold")
    fig.text(.055, .048, "A–C show medians through year 30 relative to unchanged taxes. D compares induced receipts with costs\n"
             "at the same higher tax rate. The simulation uses 4,096 draws and protects baseline investment in shortfall years.",
             fontsize=9, color=GRAY, va="center")
    save(fig, "spending")


def holdout():
    data = pd.read_csv(ROOT / "validation/predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.4), sharey=True)
    fig.subplots_adjust(left=.085, right=.959, top=.68, bottom=.195, wspace=.14)
    header(fig, "Output losses beyond the estimation window",
           "Models fitted on years 0–5. Higher values indicate larger losses in real GDP per capita.")
    for ax, panel, label in zip(axes, ["AFG", "IMF"], ["A   AFG", "B   IMF OECD"]):
        p = data[data.panel == panel]
        d = p[p.model == "memory"].sort_values("h")
        ax.fill_between(d.h, d.observed - 1.645*d.obs_lp_se, d.observed + 1.645*d.obs_lp_se,
                        color="#E2EBF2", lw=0)
        ax.plot(d.h, d.observed, color=NAVY, marker="o", lw=2.25, label="Observed LP")
        for model, name, color, style in [
            ("memory", "Four-factor memory", RUST, "-"), ("flat_h5", "Constant from year 5", TEAL, "--"),
            ("S17_upper", "S17 upper bound", GRAY, ":"),
        ]:
            t = p[p.model == model].sort_values("h")
            ax.plot(t.h, t.forecast, color=color, ls=style, lw=2.25, label=name)
        ax.axhline(0, lw=.7, color=GRAY)
        ax.set(xticks=range(6, 11), xlabel="Year after reform")
        ax.grid(axis="y")
        ax.set_title(label, fontsize=11, weight="bold", loc="left", pad=12)
    axes[0].set_ylabel("Loss in log points")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=4, bbox_to_anchor=(.045, .836),
               columnspacing=1.6, fontsize=9.4)
    fig.text(.055, .055, "Shading shows pointwise 90% intervals for the local projections per tax increase of 1% of GDP.\n"
             "Forecast-error tests account for the shared countries and dependence across horizons.", va="center",
             color=GRAY, fontsize=9)
    save(fig, "holdout")


def historical():
    paths = pd.read_csv(ROOT / "historical/paths.csv")
    estimates = pd.read_csv(ROOT / "historical/estimates.csv")
    d = estimates.query("panel == 'afg_aug' and metric == 'log_discounted'").set_index(["sample", "controls"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.4), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.082, right=.97, top=.684, bottom=.215, wspace=.64)
    header(fig, "How the sample affects estimated tax receipts",
           "Real receipts per capita following a legislated tax increase of 1% of GDP in 16 OECD countries.")
    ax = axes[0]
    h = np.arange(11)
    for mode, color, label, marker in [
        ("varying", NAVY, "Varying sample (576 to 496)", "o"),
        ("constant", TEAL, "Fixed sample (496)", "s"),
    ]:
        row = paths.query("panel == 'afg_aug' and sample == 'full' and sample_by_horizon == @mode").iloc[0]
        cum = np.cumsum(np.array([row[f"beta_{i}"] for i in h]) * (.96*np.exp(.015))**h)
        np.testing.assert_allclose(cum[[1, 5, 10]], [row[f"cumulative_{j}"] for j in (1, 5, 10)])
        ax.plot(h, cum, color=color, marker=marker, ms=4, lw=2, label=label)
    ax.axhline(0, color=GRAY, lw=.8)
    ax.set(xticks=h, xlabel="Year after reform", ylim=(-.5, 3.1), ylabel="Discounted log points")
    ax.set_title("A   Cumulative response", loc="left", weight="bold", fontsize=11, pad=12)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8.6, handlelength=1.4)
    ax = axes[1]
    choices = [("full", "base"), ("matched", "base"), ("matched", "S7_preann"),
               ("strict", "base"), ("strict", "preann")]
    labels = ["Full (496)", "Matched (304)", "Matched + WEO", "Strict (291)", "Strict + WEO"]
    y = np.array([0, 1.45, 2.45, 3.9, 4.9])
    ax.axvline(0, color=GRAY, lw=1, ls="--")
    for i, key in enumerate(choices):
        row = d.loc[key]
        col = RUST if key[1] != "base" else NAVY
        ax.plot([row.difference_cr2_lo90, row.difference_cr2_hi90], [y[i]]*2, color=col, lw=2)
        ax.plot(row.difference, y[i], marker="o", color=col, ms=6)
    ax.set(yticks=y, yticklabels=labels, ylim=(5.55, -.65), xlim=(-4.6, 1), xlabel="Difference in annual log points")
    ax.tick_params(axis="y", labelsize=9)
    ax.set_title("B   Years 2–10 minus years 0–1", loc="left", weight="bold", fontsize=11, pad=12)
    ax.grid(axis="x")
    fig.text(.055, .083, "A uses the same horizon-specific break controls for both samples. B uses common controls within\n"
             "each window comparison and 90% CR2 intervals clustered by country. Strict timing requires both exact GDP\n"
             "forecast targets before announcement. Counts are country-years.", fontsize=9, color=GRAY, va="center")
    save(fig, "historical")


def horizons():
    data = pd.read_csv(ROOT / "robustness/horizons.csv")
    d = data[data.upper_pct == 80].copy()
    labels = {
        "causal_aug_primary": "Primary", "causal_adler_exact": "Adler", "causal_aug_markov": "Markov",
        "causal_base_afg": "AFG baseline", "causal_unantic": "Unanticipated",
        "causal_imf_ext": "IMF extended", "causal_us_rr": "United States",
        "A_full_sample_1978_2014": "A   Full sample", "B_matched_1990_2014_base": "B   Matched",
        "C_preann_1990_2014_weo": "C   Pre-announcement", "C_matched_1990_2014_weo": "C   Pre-implementation",
        "D_matched_1990_2014_weo_stress": "D   Fiscal stress", "C_unantic_1990_2014_weo": "C   Unanticipated",
    }
    assert set(d.spec) == set(labels)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.7), sharey=True)
    fig.subplots_adjust(left=.243, right=.97, top=.755, bottom=.16, wspace=.16)
    header(fig, "How often does a longer horizon reduce the fiscal return?",
           "Paired draws for years 1 and 30 without reinvestment. The tax grid spans 5% to 80% of GDP.")
    y = np.arange(len(d)) + np.where(d.group == "core", 0, np.where(d.group == "alternative", .6, 1.2))
    cols = d.group.map({"core": NAVY, "alternative": RUST, "forecasts": TEAL})
    for ax, var, title in zip(axes, ["p_left", "p_sfr_falls"], ["A   Lower revenue peak rate", "B   Lower marginal return at 36%"]):
        ax.set_title(title, weight="bold", loc="left", pad=12, fontsize=10.5)
        if var == "p_left":
            ax.hlines(y, 100 * d.p_left, 100 * d.p_left_if_all_tied_edges_left, lw=2, colors=cols)
            ax.scatter(100 * d.p_left_if_all_tied_edges_left, y, s=35, facecolor="white", edgecolor=cols, zorder=2)
        ax.scatter(100 * d[var], y, s=35, c=cols, zorder=3)
        ax.set(xticks=np.arange(0, 101, 20), xlim=(-1, 102), yticks=y, ylim=(max(y) + .65, -.65))
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="x")
        ax.axvline(50, lw=1, ls="--", color="#A5B2BC")
        for div in [4.8, 7.4]:
            ax.axhline(div, lw=.7, color="#A5B2BC")
    axes[0].set_yticklabels(d.spec.map(labels), fontsize=9.4)
    fig.legend(handles=[Line2D([], [], color=c, ls="", marker="o", label=l) for c, l in
                        [(NAVY, "Core models"), (RUST, "Alternative samples"), (TEAL, "Forecast specifications")]],
               loc="upper left", ncol=3, bbox_to_anchor=(.035, .866), handletextpad=.15)
    fig.text(.055, .058, "Filled points count strict declines. Open endpoints also count all draws tied at a shared grid boundary\n"
             "as declines. These are alternative treatments of ties. The marginal return uses a local change around 36%.",
             va="center", fontsize=9, color=GRAY)
    save(fig, "horizons")


if __name__ == "__main__":
    spending()
    holdout()
    historical()
    horizons()
