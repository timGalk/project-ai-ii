"""M5: SHAP reasons for the supervised model's ranked list.

Exact TreeSHAP values (``shap.TreeExplainer``) on the model's raw log-odds output.
For every provider explained, the SHAP values plus the baseline add up to the
model's ``decision_function``, and that sum is checked. A provider's top-3
reasons are the features with the largest **positive** SHAP values, i.e. what
pushed that provider up the ranking.

The frozen model isn't saved by ``src.model.supervised``. This module refits it
on the same train data; the fit is deterministic (``random_state=0``), and every
test score is checked against ``scores_2024_supervised.parquet`` before
explaining.

Outputs:
* ``data/processed/top_list_2024.csv`` (git-ignored): the top 1% with rank, NPI,
  score, specialty, state and three reasons. This is the investigator list and
  identifies providers, so it never goes into the repo.
* ``reports/top_list_reasons.md`` (committed): **aggregates only**. Reason
  frequencies, the specialty mix, and common reason pairs; groups smaller than
  ``MIN_GROUP`` are suppressed. No NPIs, names, states or individual ranks.

Run after ``src.model.supervised``::

    python -m src.model.explain
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier

from src.features.build import FEATURE_DESCRIPTIONS, NPI_COL, SPECIALTY_COL, YEAR_COL, build_features
from src.model.peer_z import MODEL_FEATURES
from src.model.supervised import CANDIDATES, supervised_features

N_REASONS = 3
MIN_GROUP = 10
STATE_COL = "Rndrng_Prvdr_State_Abrvtn"

LABELS = {
    **{f"log_{f}": FEATURE_DESCRIPTIONS[f] for f in MODEL_FEATURES},
    **{f"z_{f}": f"{FEATURE_DESCRIPTIONS[f]} vs specialty peers" for f in MODEL_FEATURES},
    "log_Tot_Benes": "number of beneficiaries",
    "log_Tot_Srvcs": "number of services",
    "log_Tot_Mdcr_Pymt_Amt": "total Medicare payment",
    "drug_pymt_share": "share of payment for Part B drugs",
    "is_org": "organisation (not an individual)",
}


def _natural(name: str, v: np.ndarray) -> np.ndarray:
    """Undo the model's log transform so details read in real units (log1p for volumes, log for ratios)."""
    if name.startswith("log_Tot_"):
        return np.expm1(v)
    return np.exp(v) if name.startswith("log_") else v


def shap_reasons(model: HistGradientBoostingClassifier, X: pd.DataFrame, reference: pd.DataFrame | None = None,
                 n_reasons: int = N_REASONS) -> pd.DataFrame:
    """Exact TreeSHAP per row (log-odds), with the top positive contributors as reasons.

    Returns ``shap_<feature>`` columns, ``shap_base``, and ``reason_k`` / ``reason_k_detail``
    (``<NA>`` when fewer than ``k`` features push the score up). The index is ``X``'s.
    The medians quoted in the details come from ``reference`` (e.g. the whole cohort), defaulting to ``X``.
    """
    if not isinstance(model, HistGradientBoostingClassifier):
        raise TypeError("shap_reasons supports the tree model only (the chosen hgb_depth3)")
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(X))
    base = float(np.ravel(explainer.expected_value)[0])
    err = np.abs(values.sum(axis=1) + base - model.decision_function(X)).max()
    if err > 1e-6:
        raise RuntimeError(f"SHAP values do not add up to the model output (max error {err:.2e})")

    cols = list(X.columns)
    out = pd.DataFrame(values, index=X.index, columns=[f"shap_{c}" for c in cols])
    out["shap_base"] = base
    order = np.argsort(-values, axis=1, kind="stable")[:, :n_reasons]
    top_vals = np.take_along_axis(values, order, axis=1)
    x = X.to_numpy(dtype="float64")
    medians = np.nanmedian((X if reference is None else reference[cols]).to_numpy(dtype="float64"), axis=0)
    for k in range(n_reasons):
        idx = order[:, k]
        names = np.asarray(cols, dtype=object)[idx]
        detail = []
        for n, v, j, s in zip(names, x[np.arange(len(x)), idx], idx, top_vals[:, k]):
            val, med = _natural(n, np.array([v, medians[j]]))
            side = "higher than" if v > medians[j] else "lower than" if v < medians[j] else "equal to"
            fmt = (lambda a: f"{a:,.0f}") if max(abs(val), abs(med)) >= 1000 else (lambda a: f"{a:.3g}")
            detail.append(f"{LABELS.get(n, n)} = {fmt(val)}, {side} the median {fmt(med)} (+{s:.2f} log-odds)")
        positive = top_vals[:, k] > 0
        out[f"reason_{k + 1}"] = pd.array(np.where(positive, names, None), dtype="string")
        out[f"reason_{k + 1}_detail"] = pd.array(np.where(positive, detail, None), dtype="string")
    return out


def aggregate_report(top: pd.DataFrame, n_cohort: int, min_group: int = MIN_GROUP) -> str:
    """Markdown with aggregate reason and specialty counts only (small groups suppressed)."""
    def table(counts: pd.Series, header: str) -> list[str]:
        rows = [f"| {header} | Providers | Share of top 1% |", "|---|---:|---:|"]
        shown = counts[counts >= min_group]
        rows += [f"| {k} | {v:,} | {v / len(top):.1%} |" for k, v in shown.items()]
        if (hidden := int(counts[counts < min_group].sum())):
            rows.append(f"| *other (groups < {min_group})* | {hidden:,} | {hidden / len(top):.1%} |")
        return rows

    label = lambda s: s.map(lambda v: LABELS.get(v, v) if isinstance(v, str) else "none")  # noqa: E731
    any_top3 = pd.concat([top[f"reason_{k}"] for k in range(1, N_REASONS + 1)]).dropna()
    pairs = (label(top["reason_1"]) + " + " + label(top["reason_2"])).value_counts().head(8)
    lines = [
        "# M5: reasons for the supervised model's top 1%",
        "",
        "Generated by `python -m src.model.explain`; do not edit by hand. Exact TreeSHAP on the frozen model's "
        f"log-odds output. Top 1% = {len(top):,} of {n_cohort:,} CY2024 providers. **Aggregates only**: the "
        "provider-level list (`data/processed/top_list_2024.csv`) stays out of the repo, and groups smaller "
        f"than {min_group} are suppressed.",
        "",
        "## Main reason (largest positive SHAP value)",
        "",
        *table(label(top["reason_1"]).value_counts(), "Reason"),
        "",
        "## Reason appears anywhere in the top 3",
        "",
        *table(label(any_top3).value_counts(), "Reason"),
        "",
        "## Most common pairs (reason 1 + reason 2)",
        "",
        *table(pairs, "Pair"),
        "",
        "## Specialty mix of the top 1%",
        "",
        *table(top[SPECIALTY_COL].value_counts().head(12), "Specialty"),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SHAP reasons for the supervised model's top 1%.")
    ap.add_argument("--partb", type=Path, default=Path("data/processed/partb.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/processed/labels_train_primary.parquet"))
    ap.add_argument("--scores", type=Path, default=Path("data/processed/scores_2024_supervised.parquet"))
    ap.add_argument("--train-year", type=int, default=2022)
    ap.add_argument("--test-year", type=int, default=2024)
    ap.add_argument("--top-share", type=float, default=0.01)
    ap.add_argument("--out", type=Path, default=Path("data/processed/top_list_2024.csv"))
    ap.add_argument("--report", type=Path, default=Path("reports/top_list_reasons.md"))
    args = ap.parse_args(argv)

    partb = pd.read_parquet(args.partb)
    feats = build_features(partb)
    labels = pd.read_parquet(args.labels)
    X_train = supervised_features(feats[feats[YEAR_COL] == args.train_year])
    y_map = labels.assign(npi=labels["npi"].astype("string")).set_index("npi")["y"]
    X_train = X_train[X_train.index.isin(y_map.index)]
    y = y_map.reindex(X_train.index).to_numpy(dtype=int)

    saved = pd.read_parquet(args.scores)
    chosen = saved["model"].iloc[0]
    model = clone(CANDIDATES[chosen]).fit(X_train, y)
    X_test = supervised_features(feats[feats[YEAR_COL] == args.test_year])
    refit = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)
    saved_scores = saved.assign(**{NPI_COL: saved[NPI_COL].astype("string")}).set_index(NPI_COL)["score"]
    gap = float(np.abs(refit - saved_scores.reindex(refit.index)).max())
    if not gap < 1e-9:
        raise SystemExit(f"refit model does not reproduce {args.scores} (max gap {gap:.2e})")

    k = int(np.ceil(args.top_share * len(refit)))
    top_npi = refit.sort_values(ascending=False, kind="stable").index[:k]
    reasons = shap_reasons(model, X_test.loc[top_npi], reference=X_test)
    ctx = (partb[partb[YEAR_COL] == args.test_year]
           .assign(**{NPI_COL: lambda d: d[NPI_COL].astype("string")})
           .set_index(NPI_COL)[[SPECIALTY_COL, STATE_COL]])
    top = pd.DataFrame({"rank": np.arange(1, k + 1), "score": refit.loc[top_npi].to_numpy()}, index=top_npi)
    top = top.join(ctx).join(reasons)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keep = ["rank", "score", SPECIALTY_COL, STATE_COL] + [f"reason_{i}{s}" for i in range(1, N_REASONS + 1) for s in ("", "_detail")]
    top[keep].rename_axis(NPI_COL).reset_index().to_csv(args.out, index=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(aggregate_report(top, len(refit)))
    print(f"explained top {k:,} of {len(refit):,}; refit gap {gap:.1e}; wrote {args.out} and {args.report}")
    print(top["reason_1"].value_counts().to_string())


if __name__ == "__main__":
    main()
