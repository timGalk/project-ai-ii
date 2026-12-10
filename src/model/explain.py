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
* ``data/processed/top_list_2024_shap.parquet`` (git-ignored): full-precision
  contributions, baseline, model log-odds and score for checking each explanation.
* ``reports/shap_validation.json``: aggregate verification errors and dependency
  versions; no provider identifiers.

Run after ``src.model.supervised``::

    python -m src.model.explain
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier

from src.features.build import FEATURE_DESCRIPTIONS, NPI_COL, SPECIALTY_COL, YEAR_COL, build_features
from src.model.peer_z import MODEL_FEATURES
from src.model.supervised import CANDIDATES, supervised_features, training_data
from src.eval.leakage import require_passed_audit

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
    if X.empty or not X.columns.is_unique or not 1 <= n_reasons <= len(X.columns):
        raise ValueError("explanations need rows, unique feature names and a valid number of reasons")
    import shap

    explainer = shap.TreeExplainer(model, model_output="raw", feature_perturbation="tree_path_dependent")
    values = np.asarray(explainer.shap_values(X))
    base = float(np.ravel(explainer.expected_value)[0])
    if values.shape != X.shape or not np.isfinite(values).all() or not np.isfinite(base):
        raise RuntimeError("TreeSHAP returned non-finite or incorrectly shaped contributions")
    err = np.abs(values.sum(axis=1) + base - model.decision_function(X)).max()
    if not np.isfinite(err) or err > 1e-6:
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
            if not np.isfinite(val):
                description = f"{LABELS.get(n, n)} is missing"
            elif not np.isfinite(med):
                description = f"{LABELS.get(n, n)} = {val:.3g}; reference median unavailable"
            else:
                side = "higher than" if v > medians[j] else "lower than" if v < medians[j] else "equal to"
                fmt = (lambda a: f"{a:,.0f}") if max(abs(val), abs(med)) >= 1000 else (lambda a: f"{a:.3g}")
                description = f"{LABELS.get(n, n)} = {fmt(val)}, {side} the median {fmt(med)}"
            detail.append(f"{description} (+{s:.3g} model log-odds)")
        positive = top_vals[:, k] > 0
        out[f"reason_{k + 1}"] = pd.array(np.where(positive, names, None), dtype="string")
        out[f"reason_{k + 1}_detail"] = pd.array(np.where(positive, detail, None), dtype="string")
    out.attrs["max_additivity_error"] = float(err)
    return out


def verify_saved_scores(refit: pd.Series, saved_scores: pd.Series) -> float:
    """Verify full identity coverage before comparing; missing rows cannot hide as NaN."""
    if (saved_scores.index.has_duplicates or refit.index.has_duplicates
            or not saved_scores.index.isin(refit.index).all()
            or not refit.index.isin(saved_scores.index).all()
            or not np.isfinite(saved_scores.to_numpy()).all()
            or not np.isfinite(refit.to_numpy()).all()):
        raise ValueError("saved scores must uniquely cover every test-year provider with finite values")
    gap = float(np.abs(refit - saved_scores.reindex(refit.index)).max())
    if not gap < 1e-9:
        raise ValueError(f"refit model does not reproduce saved scores (max gap {gap:.2e})")
    return gap


def eligible_scores(scores: pd.Series, eligible: pd.DataFrame, test_year: int) -> pd.Series:
    """Apply E2 eligibility without reading targets or changing score order."""
    if (eligible.npi.astype("string").duplicated().any()
            or set(eligible.feature_year.unique()) != {test_year}
            or not eligible.npi.astype("string").isin(scores.index).all()):
        raise ValueError("invalid or incomplete test eligibility cohort")
    return scores[scores.index.isin(eligible.npi.astype("string"))]


def aggregate_report(top: pd.DataFrame, n_cohort: int, min_group: int = MIN_GROUP,
                     top_share: float = 0.01, test_year: int = 2024) -> str:
    """Markdown with aggregate reason and specialty counts only (small groups suppressed)."""
    def table(counts: pd.Series, header: str) -> list[str]:
        rows = [f"| {header} | Providers | Share of top {top_share * 100:g}% |", "|---|---:|---:|"]
        shown = counts[counts >= min_group]
        rows += [f"| {k} | {v:,} | {v / len(top):.1%} |" for k, v in shown.items()]
        if (hidden := int(counts[counts < min_group].sum())):
            rows.append(f"| *other (groups < {min_group})* | {hidden:,} | {hidden / len(top):.1%} |")
        return rows

    label = lambda s: s.map(lambda v: LABELS.get(v, v) if isinstance(v, str) else "none")  # noqa: E731
    any_top3 = pd.concat([top[f"reason_{k}"] for k in range(1, N_REASONS + 1)]).dropna()
    pairs = (label(top["reason_1"]) + " + " + label(top["reason_2"])).value_counts().head(8)
    lines = [
        f"# M5: reasons for the supervised model's top {top_share * 100:g}%",
        "",
        "Generated by `python -m src.model.explain`; do not edit by hand. Exact TreeSHAP on the frozen model's "
        f"log-odds output. Top {top_share * 100:g}% = {len(top):,} of {n_cohort:,} eligible CY{test_year} providers. **Aggregates only**: the "
        "provider-level list (`data/processed/top_list_2024.csv`) stays out of the repo, and groups smaller "
        f"than {min_group} are suppressed.",
        "",
        "Explanations use tree-path-dependent TreeSHAP with raw model output. Each reason is a positive "
        "contribution relative to the explainer baseline, not evidence of wrongdoing. Class-weighted model "
        "scores are not calibrated fraud probabilities. Comparisons in reason text use whole-year feature "
        "medians; those medians are descriptive and are not the SHAP baseline.",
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
        f"## Specialty mix of the top {top_share * 100:g}%",
        "",
        *table(top[SPECIALTY_COL].value_counts().head(12), "Specialty"),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SHAP reasons for the supervised model's top 1%.")
    ap.add_argument("--partb", type=Path, default=Path("data/processed/partb.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/processed/labels_train_primary.parquet"))
    ap.add_argument("--scores", type=Path, default=Path("data/processed/scores_2024_supervised.parquet"))
    ap.add_argument("--test-labels", type=Path, default=Path("data/processed/labels_test_primary.parquet"),
                    help="eligibility cohort only; target values are not used to rank or explain")
    ap.add_argument("--train-year", type=int, default=2022)
    ap.add_argument("--test-year", type=int, default=2024)
    ap.add_argument("--top-share", type=float, default=0.01)
    ap.add_argument("--out", type=Path, default=Path("data/processed/top_list_2024.csv"))
    ap.add_argument("--report", type=Path, default=Path("reports/top_list_reasons.md"))
    ap.add_argument("--validation-report", type=Path, default=Path("reports/shap_validation.json"))
    args = ap.parse_args(argv)
    require_passed_audit(args.partb.parent)
    if not 0 < args.top_share <= 1:
        raise SystemExit("--top-share must be in (0, 1]")

    partb = pd.read_parquet(args.partb)
    labels = pd.read_parquet(args.labels)
    X_train, y = training_data(partb, labels, args.train_year)

    saved = pd.read_parquet(args.scores)
    if (saved.empty or saved["model"].isna().any() or saved["model"].nunique() != 1
            or set(saved[YEAR_COL].unique()) != {args.test_year}):
        raise SystemExit("saved scores must name one model and the requested test year")
    chosen = saved["model"].iloc[0]
    if chosen not in CANDIDATES or not isinstance(CANDIDATES[chosen], HistGradientBoostingClassifier):
        raise SystemExit("TreeSHAP requires saved predictions from the frozen tree model")
    print(f"Refitting {chosen} on {len(X_train):,} training providers...", flush=True)
    model = clone(CANDIDATES[chosen]).fit(X_train, y)
    X_test = supervised_features(build_features(partb[partb[YEAR_COL] == args.test_year]))
    refit = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)
    saved_scores = saved.assign(**{NPI_COL: saved[NPI_COL].astype("string")}).set_index(NPI_COL)["score"]
    eligible = pd.read_parquet(args.test_labels, columns=["npi", "feature_year"])
    try:
        gap = verify_saved_scores(refit, saved_scores)
        refit = eligible_scores(refit, eligible, args.test_year)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    k = int(np.ceil(args.top_share * len(refit)))
    top_npi = refit.sort_values(ascending=False, kind="stable").index[:k]
    print(f"Saved scores reproduced (max gap {gap:.2e}); explaining {k:,} eligible providers...", flush=True)
    reasons = shap_reasons(model, X_test.loc[top_npi], reference=X_test)
    ctx = (partb[partb[YEAR_COL] == args.test_year]
           .assign(**{NPI_COL: lambda d: d[NPI_COL].astype("string")})
           .set_index(NPI_COL)[[SPECIALTY_COL, STATE_COL]])
    top = pd.DataFrame({"rank": np.arange(1, k + 1), "score": refit.loc[top_npi].to_numpy()}, index=top_npi)
    top = top.join(ctx).join(reasons)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keep = ["rank", "score", SPECIALTY_COL, STATE_COL] + [f"reason_{i}{s}" for i in range(1, N_REASONS + 1) for s in ("", "_detail")]
    top[keep].rename_axis(NPI_COL).reset_index().to_csv(args.out, index=False)
    # Keep full precision locally so the explanation can be audited after this run.
    shap_out = args.out.with_name(args.out.stem + "_shap.parquet")
    numeric = reasons.filter(regex=r"^shap_").copy()
    numeric["model_log_odds"] = model.decision_function(X_test.loc[top_npi])
    numeric["score"] = refit.loc[top_npi]
    numeric.rename_axis(NPI_COL).reset_index().to_parquet(shap_out, index=False)
    validation = {
        "model": chosen, "feature_perturbation": "tree_path_dependent", "model_output": "raw",
        "train_year": args.train_year, "test_year": args.test_year,
        "cohort_size": len(refit), "explained_rows": k, "top_share": args.top_share,
        "max_saved_score_gap": gap, "max_additivity_error": reasons.attrs["max_additivity_error"],
        "versions": {name: version(name) for name in ("shap", "scikit-learn", "numpy", "pandas")},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(aggregate_report(top, len(refit), top_share=args.top_share, test_year=args.test_year)
                          + f"\nVerification: maximum saved-score gap {gap:.2e}; maximum SHAP additivity error "
                          + f"{validation['max_additivity_error']:.2e}. Full-precision contributions stay in the private data directory.\n")
    args.validation_report.parent.mkdir(parents=True, exist_ok=True)
    args.validation_report.write_text(json.dumps(validation, indent=2) + "\n")
    print(f"explained top {k:,} of {len(refit):,}; refit gap {gap:.1e}; wrote {args.out} and {args.report}")
    print(top["reason_1"].value_counts().to_string())


if __name__ == "__main__":
    main()
