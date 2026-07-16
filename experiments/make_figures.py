"""Freeze the Chapter 5 result figures from a saved result bundle.

Reads the CSV artifacts under a results directory (default
``experiments/results/full_window``) and writes publication figures to
``<results>/figures``. Six figures, one per headline finding:

    fig1_pbo.png              PBO by pool (mean + beta-neutral), vs the 0.5 line
    fig2_dsr.png              Deflated Sharpe Ratio by pool, vs the 0.95 line
    fig3_ranking_stability.png  Spearman train/test rank correlation, per-fold spread
    fig4_cost_of_overfitting.png  train vs OOS vs oracle return, per pool
    fig5_pl_vs_divergence.png     predicted PL vs realised divergence (mechanism)
    fig6_optimal_width_regime.png in-sample optimal width by bull/bear/chop

Colours: the Okabe-Ito colourblind-safe palette (Okabe & Ito 2008), one fixed hue
per pool so identity is consistent across every figure. Requires the ``plot``
extra (``pip install -e ".[plot]"``).

Run from the repository root::

    python experiments/make_figures.py
    python experiments/make_figures.py --results-dir experiments/results/full_window
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


# Pools ordered along the volatility ladder (control -> most volatile).
POOL_ORDER = [
    "dai_usdc_001",
    "wsteth_weth_001",
    "usdc_weth_005",
    "usdc_weth_030",
    "wbtc_weth_005",
]
POOL_LABEL = {
    "dai_usdc_001": "DAI/USDC\n0.01%",
    "wsteth_weth_001": "wstETH/WETH\n0.01%",
    "usdc_weth_005": "USDC/WETH\n0.05%",
    "usdc_weth_030": "USDC/WETH\n0.30%",
    "wbtc_weth_005": "WBTC/WETH\n0.05%",
}
# Okabe-Ito, one fixed hue per pool (colour follows the entity, never its rank).
POOL_COLOR = {
    "dai_usdc_001": "#0072B2",     # blue
    "wsteth_weth_001": "#009E73",  # bluish green
    "usdc_weth_005": "#E69F00",    # orange
    "usdc_weth_030": "#D55E00",    # vermillion
    "wbtc_weth_005": "#CC79A7",    # reddish purple
}
# Regime hues (diverging-ish: bull warm-up, bear cool, chop neutral).
REGIME_COLOR = {"bull": "#009E73", "bear": "#D55E00", "chop": "#999999"}
INK = "#222222"
MUTED = "#888888"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#DDDDDD",
        "grid.linewidth": 0.8,
    })


def _ordered(df: pd.DataFrame, key: str = "pool") -> pd.DataFrame:
    present = [p for p in POOL_ORDER if p in set(df[key])]
    return df.set_index(key).loc[present].reset_index()


def _bar_labels(ax, bars, fmt="{:.3f}", dy=0.0):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(fmt.format(height), (bar.get_x() + bar.get_width() / 2, height),
                    ha="center", va="bottom" if height >= 0 else "top",
                    fontsize=8.5, color=INK, xytext=(0, 2 if height >= 0 else -2),
                    textcoords="offset points")


def _save(fig, path: Path, note: str) -> None:
    wrapped = textwrap.fill(note, width=150)
    lines = wrapped.count("\n") + 1
    fig.text(0.012, 0.006, wrapped, fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.015 + 0.022 * lines, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_pbo(results_dir: Path, out: Path) -> None:
    df = _ordered(pd.read_csv(results_dir / "pbo.csv"))
    x = range(len(df))
    labels = [POOL_LABEL[p] for p in df["pool"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], df["pbo_mean"], w, color="#0072B2", label="PBO (mean, selection-consistent)")
    b2 = ax.bar([i + w / 2 for i in x], df["pbo_sharpe_neutral"], w, color="#E69F00", label="PBO (Sharpe, beta-neutral)")
    ax.axhline(0.5, color=MUTED, ls="--", lw=1.2)
    ax.text(len(df) - 0.5, 0.52, "coin flip (0.5)", fontsize=8, color=MUTED, ha="right")
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Probability of Backtest Overfitting")
    ax.set_title("PBO / CSCV by pool (complement to walk-forward)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _save(fig, out, "CLMM-Bench, 2023-07..2026-06, daily returns, S=16, 30-config reset grid. CSCV is exchangeable-time; read with walk-forward.")


def fig_dsr(results_dir: Path, out: Path) -> None:
    df = _ordered(pd.read_csv(results_dir / "dsr.csv"))
    x = range(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    b1 = ax.bar([i - w / 2 for i in x], df["deflated_sharpe_ratio"], w,
                color="#0072B2", label="DSR (N=30 trials)")
    b2 = ax.bar([i + w / 2 for i in x], df["deflated_sharpe_ratio_effective_n"], w,
                color="#56B4E9", label="DSR (effective N)")
    ax.axhline(0.95, color=MUTED, ls="--", lw=1.2)
    ax.text(-0.35, 0.965, "0.95 significance", fontsize=8, color=MUTED, ha="left")
    _bar_labels(ax, b1, fmt="{:.2f}")
    _bar_labels(ax, b2, fmt="{:.2f}")
    ax.set_xticks(list(x))
    ax.set_xticklabels([POOL_LABEL[p] for p in df["pool"]])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Deflated Sharpe Ratio")
    ax.set_title("Grid winner's Sharpe after multiple-testing correction")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    _save(fig, out, "DSR (Bailey & Lopez de Prado 2014), daily obs. Effective N discounts collinear trials. wstETH DSR=1.0 reflects a low-vol peg-drift Sharpe (see dsr.csv), not robust edge.")


def fig_ranking_stability(results_dir: Path, out: Path) -> None:
    df = pd.read_csv(results_dir / "ranking_stability.csv")
    present = [p for p in POOL_ORDER if p in set(df["pool"])]
    data = [df.loc[df["pool"] == p, "spearman"].values for p in present]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showmeans=True,
                    medianprops=dict(color=INK, lw=1.5),
                    meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=INK, markersize=6))
    for patch, p in zip(bp["boxes"], present):
        patch.set_facecolor(POOL_COLOR[p])
        patch.set_alpha(0.65)
        patch.set_edgecolor(INK)
    ax.axhline(0.0, color=MUTED, ls="--", lw=1.0)
    ax.set_xticklabels([POOL_LABEL[p] for p in present])
    ax.set_ylabel("Spearman train vs test rank correlation")
    ax.set_title("Walk-forward ranking stability across folds")
    _save(fig, out, "Per-fold Spearman of the 30-config ranking, train vs test. Diamond = mean; box = IQR. 6m train / 3m test, monthly step.")


def fig_cost_of_overfitting(results_dir: Path, out: Path) -> None:
    df = _ordered(pd.read_csv(results_dir / "cross_pool_summary.csv"))
    x = range(len(df))
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    w = 0.26
    series = [
        ("avg_train_return", "#56B4E9", "in-sample (train)"),
        ("avg_oos_return", "#D55E00", "out-of-sample (selected)"),
        ("avg_oracle_return", "#009E73", "oracle (best OOS)"),
    ]
    for k, (col, color, label) in enumerate(series):
        ax.bar([i + (k - 1) * w for i in x], df[col] * 100.0, w, color=color, label=label)
    ax.axhline(0.0, color=MUTED, lw=1.0)
    ax.set_xticks(list(x))
    ax.set_xticklabels([POOL_LABEL[p] for p in df["pool"]])
    ax.set_ylabel("Average fold return (%)")
    ax.set_title("Cost of overfitting: in-sample vs out-of-sample vs oracle")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, out, "Walk-forward folds; the in-sample -> OOS drop and the gap to the fold oracle are the cost of parameter selection.")


def fig_pl_vs_divergence(results_dir: Path, out: Path) -> None:
    df = pd.read_csv(results_dir / "regime_pl.csv")
    sig = pd.read_csv(results_dir / "regime_significance.csv").set_index("pool") \
        if (results_dir / "regime_significance.csv").is_file() else None
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for p in POOL_ORDER:
        sub = df[df["pool"] == p]
        if sub.empty:
            continue
        corr = sub["predicted_pl"].corr(sub["divergence_loss"])
        if sig is not None and p in sig.index:
            partial = sig.loc[p, "pl_div_partial_corr_given_rv"]
            label = "{}  (r={:.2f}, partial|RV={:+.2f})".format(
                POOL_LABEL[p].replace("\n", " "), corr, partial)
        else:
            label = "{}  (r={:.2f})".format(POOL_LABEL[p].replace("\n", " "), corr)
        ax.scatter(sub["predicted_pl"], sub["divergence_loss"], s=34,
                   color=POOL_COLOR[p], alpha=0.75, edgecolor="white", linewidth=0.5,
                   label=label)
    ax.set_xlabel("Predicted Predictable Loss (token1 -- levels differ by pool numeraire)")
    ax.set_ylabel("Realised divergence loss (token1)")
    ax.set_title("Predictable Loss vs realised divergence, by regime window")
    ax.legend(frameon=False, fontsize=8, loc="best")
    _save(fig, out, "Each point = one monthly window. r is partly mechanical (both track variance); partial|RV isolates the 1/width effect. PL = -capital x variance / (2 x width).")


def fig_optimal_width_regime(results_dir: Path, out: Path) -> None:
    df = pd.read_csv(results_dir / "regime_summary.csv")
    sig = pd.read_csv(results_dir / "regime_significance.csv").set_index("pool") \
        if (results_dir / "regime_significance.csv").is_file() else None
    present = [p for p in POOL_ORDER if p in set(df["pool"])]
    regimes = ["bull", "chop", "bear"]
    x = range(len(present))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, regime in enumerate(regimes):
        vals = []
        for p in present:
            row = df[(df["pool"] == p) & (df["label"] == regime)]
            vals.append(float(row["mean_optimal_width"].iloc[0]) if not row.empty else 0.0)
        ax.bar([i + (k - 1) * w for i in x], vals, w, color=REGIME_COLOR[regime], label=regime)
    ax.set_xticks(list(x))
    ax.set_xticklabels([POOL_LABEL[p] for p in present])
    ax.set_ylabel("Mean in-sample optimal half-width")
    ax.set_title("Optimal width widens with volatility (the width~volatility trend is the robust signal)")
    ax.legend(frameon=False, fontsize=9, title="regime", loc="upper left")
    note = "Width maximising in-sample return per window, by Theil-Sen label. width~log(variance): "
    if sig is not None:
        note += "; ".join("{} r={:+.2f}".format(POOL_LABEL[p].split("\n")[0], sig.loc[p, "width_logrv_corr"])
                          for p in present if p in sig.index)
    _save(fig, out, note + ". Discrete regime-label spread is borderline (perm p~0.06).")


FIGURES = [
    ("fig1_pbo.png", fig_pbo, "pbo.csv"),
    ("fig2_dsr.png", fig_dsr, "dsr.csv"),
    ("fig3_ranking_stability.png", fig_ranking_stability, "ranking_stability.csv"),
    ("fig4_cost_of_overfitting.png", fig_cost_of_overfitting, "cross_pool_summary.csv"),
    ("fig5_pl_vs_divergence.png", fig_pl_vs_divergence, "regime_pl.csv"),
    ("fig6_optimal_width_regime.png", fig_optimal_width_regime, "regime_summary.csv"),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("experiments/results/full_window"))
    args = parser.parse_args(argv)
    _style()
    figures_dir = args.results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    made, skipped = [], []
    for name, builder, needs in FIGURES:
        if not (args.results_dir / needs).is_file():
            skipped.append("{} (missing {})".format(name, needs))
            continue
        builder(args.results_dir, figures_dir / name)
        made.append(name)

    print("figures written to {}".format(figures_dir))
    for name in made:
        print("  + {}".format(name))
    for name in skipped:
        print("  - skipped {}".format(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
