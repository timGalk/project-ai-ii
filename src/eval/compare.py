"""E5: one-time test evaluation of the frozen models against the baselines.

Run once, after the models are frozen (supervised: #15, train-only CV; peer z:
same-year peers, #16)::

    python -m src.eval.compare

Inputs (all under ``data/processed``): E2 test labels (primary + sensitivity),
D2 ``partb.parquet``, and the score files written by ``src.model.supervised``
and ``src.model.peer_z``. Output: ``reports/evaluation.md``.

Conventions:
* Population = the E2 test cohort (eligible CY2024 providers). A provider with no
  score is ranked last (``rank_unscored_last``) and kept in the denominator.
* Ties: AUC uses average ranks. Top-K metrics use ``ties="pessimistic"``
  (positives last within a tie), so ties never flatter a ranking.
* CIs: 95% paired stratified bootstrap (10,000 draws, seed 0) from
  ``metrics.paired_bootstrap``. Wilcoxon on the positives' paired percentile ranks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.eval.baselines import (
    NPI_COL,
    SPECIALTY_COL,
    peer_zscore_baseline,
    random_baseline,
    rank_unscored_last,
    total_payment_baseline,
)
from src.eval.metrics import hit_counts_at_k, paired_bootstrap, roc_auc, summarize_at_k, wilcoxon_paired
from src.eval.leakage import require_passed_audit

PROCESSED = Path("data/processed")
TEST_YEAR = 2024
RANDOM_SEEDS = (0, 1, 2, 3, 4)
MODEL = "supervised_hgb"
COMPARISONS = (
    (MODEL, "total_payment"),
    (MODEL, "peer_z_payment"),
    (MODEL, "peer_z_model"),
    ("peer_z_model", "total_payment"),
    ("peer_z_model", "peer_z_payment"),
)


def load_rankings(processed: Path, cohort: pd.DataFrame) -> dict[str, pd.Series]:
    """Scores for every ranking, aligned to the cohort's NPI order (unscored -> last)."""
    npi = cohort[NPI_COL].astype("string")

    def from_file(name: str) -> pd.Series:
        s = pd.read_parquet(processed / name, columns=[NPI_COL, "score"])
        return s.assign(**{NPI_COL: s[NPI_COL].astype("string")}).set_index(NPI_COL)["score"]

    raw = {
        MODEL: from_file("scores_2024_supervised.parquet"),
        "peer_z_model": from_file("scores_2024.parquet"),
        "peer_z_model_train_peers": from_file("scores_2024_trainpeers.parquet"),
        "total_payment": total_payment_baseline(cohort),
        "peer_z_payment": peer_zscore_baseline(cohort, group_cols=(SPECIALTY_COL,), robust=True, min_size=30,
                                               fallback="global", log1p=True),
    }
    for seed in RANDOM_SEEDS:
        raw[f"random_seed{seed}"] = random_baseline(cohort, seed=seed)
    return {name: rank_unscored_last(s.reindex(npi.to_numpy())).reset_index(drop=True) for name, s in raw.items()}


def single_metrics(rankings: dict[str, pd.Series], y: np.ndarray, payment: np.ndarray, benes: np.ndarray,
                   small_cut: float) -> pd.DataFrame:
    rows = []
    for name, s in rankings.items():
        summ = summarize_at_k(s, y, (0.01, 0.05), ties="pessimistic").set_index("k_label")
        hits = hit_counts_at_k(s, y, ties="pessimistic").set_index("k_requested")["tp"]
        top = s.to_numpy().argsort(kind="stable")[::-1][: int(summ.loc["1%", "k_used"])]
        rows.append({
            "ranking": name,
            "auc": roc_auc(s, y),
            "recall_1pct": summ.loc["1%", "recall"],
            "recall_5pct": summ.loc["5%", "recall"],
            "lift_1pct": summ.loc["1%", "lift"],
            "hits_1pct": int(summ.loc["1%", "tp"]),
            "hits_100_500_1000": "/".join(str(int(hits[k])) for k in (100, 500, 1000)),
            "avg_precision": average_precision_score(y, s),
            "spearman_payment": pd.Series(s.to_numpy()).corr(pd.Series(payment), method="spearman"),
            "small_share_top1pct": float(np.mean(benes[top] <= small_cut)),
        })
    out = pd.DataFrame(rows).set_index("ranking").astype({"hits_1pct": "float64"})
    rnd = out.loc[[f"random_seed{i}" for i in RANDOM_SEEDS]]
    out = out.drop(rnd.index)
    out.loc["random (mean of 5)"] = rnd.mean(numeric_only=True)
    out.loc["random (mean of 5)", "hits_100_500_1000"] = "—"
    return out


def paired(rankings, y) -> pd.DataFrame:
    rows = []
    for a, b in COMPARISONS:
        bs = paired_bootstrap(rankings[a], rankings[b], y, n=10_000, seed=0, ties="pessimistic").set_index(["metric", "comparison"])
        w = wilcoxon_paired(rankings[a], rankings[b], y)
        row = {"a": a, "b": b, "wilcoxon_p": w.pvalue}
        for m in ("roc_auc", "recall_at_1pct"):
            for c in ("a", "b", "a_minus_b"):
                r = bs.loc[(m, c)]
                row[f"{m}_{c}"] = (r["estimate"], r["ci_low"], r["ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


def _ci(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def render(results: dict[str, tuple[pd.DataFrame, pd.DataFrame, int, int]], small_cut: float) -> str:
    lines = [
        "# E5: test evaluation (CY2024 features → LEIE exclusions 2025-01-01 to 2026-10-20)",
        "",
        "Generated by `python -m src.eval.compare`; do not edit by hand. Models were frozen before this run:",
        "supervised = `hgb_depth3`, chosen by train-only CV (`reports/supervised_cv.md`, #15); peer z = same-year",
        "peers (#16). Population = E2 test cohort. Unscored providers are ranked last. Top-K ties are pessimistic.",
        "CIs = 95% paired stratified bootstrap, 10,000 draws.",
        "",
        "**Read as retrieval of OIG-excluded providers, not fraud detection.** With ~50 positives, differences",
        "below roughly 0.08 AUC or 0.10 recall cannot be resolved.",
    ]
    for label_set, (single, pair, n, npos) in results.items():
        lines += ["", f"## Label set: {label_set} ({npos} positives / {n:,} providers)", "",
                  "| Ranking | AUC | Recall@1% | Recall@5% | Hits@1% | Hits @100/500/1000 | Avg precision | Spearman vs payment | Small-practice share of top 1% |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, r in single.iterrows():
            lines.append(f"| `{name}` | {r.auc:.3f} | {r.recall_1pct:.3f} | {r.recall_5pct:.3f} | {r.hits_1pct:.1f} | "
                         f"{r.hits_100_500_1000} | {r.avg_precision:.5f} | {r.spearman_payment:+.2f} | {r.small_share_top1pct:.1%} |")
        lines += ["", "**Paired comparisons (A − B), 95% bootstrap CI:**", "",
                  "| A | B | AUC A | AUC B | ΔAUC | ΔRecall@1% | Wilcoxon p |", "|---|---|---|---|---|---|---|"]
        for _, r in pair.iterrows():
            lines.append(f"| `{r.a}` | `{r.b}` | {_ci(r.roc_auc_a)} | {_ci(r.roc_auc_b)} | {_ci(r.roc_auc_a_minus_b)} | "
                         f"{_ci(r.recall_at_1pct_a_minus_b)} | {r.wilcoxon_p:.3g} |")
    lines += ["", f"Small practice = `Tot_Benes` ≤ {small_cut:.0f} (CY2022 train first quartile). "
              f"Base rate = the average precision of a random ranking."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="One-time E5 test evaluation.")
    ap.add_argument("--processed", type=Path, default=PROCESSED)
    ap.add_argument("--out", type=Path, default=Path("reports/evaluation.md"))
    args = ap.parse_args(argv)
    require_passed_audit(args.processed)

    partb = pd.read_parquet(args.processed / "partb.parquet")
    small_cut = float(partb.loc[partb["year"] == 2022, "Tot_Benes"].quantile(0.25))
    results = {}
    for label_set in ("primary", "sensitivity"):
        labels = pd.read_parquet(args.processed / f"labels_test_{label_set}.parquet")
        cohort = (partb[partb["year"] == TEST_YEAR]
                  .assign(**{NPI_COL: lambda d: d[NPI_COL].astype("string")})
                  .merge(labels.rename(columns={"npi": NPI_COL}).astype({NPI_COL: "string"}), on=NPI_COL, how="inner",
                         validate="one_to_one"))
        if len(cohort) != len(labels):
            raise SystemExit(f"{len(labels) - len(cohort)} labelled providers are missing from partb")
        y = cohort["y"].to_numpy(dtype=int)
        rankings = load_rankings(args.processed, cohort)
        single = single_metrics(rankings, y, cohort["Tot_Mdcr_Pymt_Amt"].to_numpy(), cohort["Tot_Benes"].to_numpy(), small_cut)
        results[label_set] = (single, paired(rankings, y), len(cohort), int(y.sum()))
        print(f"== {label_set}: {int(y.sum())} positives")
        print(single[["auc", "recall_1pct", "recall_5pct", "hits_1pct"]].round(3).to_string())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(results, small_cut))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
