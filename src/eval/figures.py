"""E5 figure: recall curves on the test year (``reports/figures/recall_curves.png``).

Two panels with a shared y-axis (recall of the 51 primary test positives):
(a) against the share of providers reviewed, (b) against the share of total
Medicare payments reviewed, i.e. how much money an investigator has to look at.
The rankings and cohort are exactly those of ``src.eval.compare``.

Colours: the dataviz reference categorical slots 1–3 (validated all-pairs, light
mode). Aqua sits below 3:1 contrast, so every line is direct-labelled as well as
in the legend; the table view is ``reports/evaluation.md``.

    python -m src.eval.figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.eval.baselines import NPI_COL  # noqa: E402
from src.eval.compare import MODEL, PROCESSED, TEST_YEAR, load_rankings  # noqa: E402
from src.eval.metrics import recall_curve  # noqa: E402
from src.eval.leakage import require_passed_audit  # noqa: E402

SURFACE, TEXT, TEXT_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
# (anchor x on the curve, label position) per panel, chosen to sit in empty space
LABEL_SPOTS = {
    "provider_share": {MODEL: (0.30, (0.06, 0.82)), "peer_z_model": (0.50, (0.60, 0.33)),
                       "total_payment": (0.72, (0.74, 0.18))},
    "payment_share": {MODEL: (0.30, (0.04, 0.72)), "peer_z_model": (0.70, (0.40, 0.80)),
                      "total_payment": (0.55, (0.62, 0.05))},
}
SERIES = {  # ranking -> (label, colour); fixed slot order
    MODEL: ("Supervised model", "#2a78d6"),
    "peer_z_model": ("Peer z-score", "#eb6834"),
    "total_payment": ("Total payment", "#1baf7a"),
}


def _thin(curve: pd.DataFrame, x: str) -> pd.DataFrame:
    """Keep the points where recall steps (plus the ends), so 1.3M rows plot as a few hundred."""
    step = curve["recall"].diff().fillna(1).ne(0) | curve["recall"].shift(-1).diff().ne(0)
    keep = step | curve.index.isin([0, len(curve) - 1])
    return curve.loc[keep, [x, "recall"]]


def plot(curves: dict[str, pd.DataFrame], n_pos: int, n: int, out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, facecolor=SURFACE)
    panels = (("provider_share", "Share of providers reviewed", "(a) Workload: providers"),
              ("payment_share", "Share of total Medicare payments reviewed", "(b) Workload: money"))
    for ax, (x, xlabel, title) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, zorder=1, label="Random ranking")
        for name, (label, colour) in SERIES.items():
            c = _thin(curves[name], x)
            ax.step(c[x], c["recall"], where="post", color=colour, lw=2, label=label, zorder=3,
                    solid_joinstyle="round", solid_capstyle="round")
            # direct label in empty space, joined to its line by a leader line (placements fixed per panel)
            at_x, text_xy = LABEL_SPOTS[x][name]
            at_y = float(np.interp(at_x, c[x], c["recall"]))
            ax.plot([at_x], [at_y], "o", ms=8, color=colour, mec=SURFACE, mew=2, zorder=4)
            ax.annotate(label, xy=(at_x, at_y), xytext=text_xy, color=TEXT, fontsize=9, va="center", zorder=5,
                        bbox={"boxstyle": "round,pad=0.2", "fc": SURFACE, "ec": "none"},
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkA": 0, "shrinkB": 4})
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(color=GRID, lw=1, ls="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel(f"Recall of excluded providers (n = {n_pos})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.suptitle(f"Recall vs review workload, CY2024 test cohort ({n:,} providers)", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Recall-vs-workload figure for the test year.")
    ap.add_argument("--processed", type=Path, default=PROCESSED)
    ap.add_argument("--out", type=Path, default=Path("reports/figures/recall_curves.png"))
    args = ap.parse_args(argv)
    require_passed_audit(args.processed)

    partb = pd.read_parquet(args.processed / "partb.parquet")
    labels = pd.read_parquet(args.processed / "labels_test_primary.parquet")
    cohort = (partb[partb["year"] == TEST_YEAR].assign(**{NPI_COL: lambda d: d[NPI_COL].astype("string")})
              .merge(labels.rename(columns={"npi": NPI_COL}).astype({NPI_COL: "string"}), on=NPI_COL,
                     how="inner", validate="one_to_one"))
    y = cohort["y"].to_numpy(dtype=int)
    rankings = load_rankings(args.processed, cohort)
    payments = cohort["Tot_Mdcr_Pymt_Amt"].to_numpy()
    curves = {name: recall_curve(rankings[name], y, payments=payments, ties="pessimistic") for name in SERIES}
    plot(curves, int(y.sum()), len(y), args.out)
    for name in SERIES:
        c = curves[name]
        r = lambda share, col="provider_share": float(np.interp(share, c[col], c["recall"]))  # noqa: E731
        print(f"{name:15s} recall @10% providers {r(0.10):.2f}  @25% {r(0.25):.2f}  @10% payments {r(0.10, 'payment_share'):.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
