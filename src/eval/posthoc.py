"""Post-hoc analyses, run after the E5 test evaluation (lead decision, 9 Dec).

Neither analysis changes the frozen primary model (``hgb_depth3``, #15) or its
selection rule. Anything that reads test labels is labelled post-hoc.

1. **Random forest robustness check.** A class-weighted random forest is
   cross-validated on the CY2022 train year with the same folds as #15. It is
   then refit on train and scored on CY2024. Its test AUC is reported as
   **post-hoc**, paired with the frozen model.
2. **Exploratory recall/workload calibration.** Each train positive's OOF
   score becomes a percentile within its validation fold. An order statistic
   proposes review budgets for nominal recall targets. These percentiles pool
   different fitted models and reference populations; the final model is refit
   on all training rows. This is not split conformal and carries no finite-sample
   recall guarantee, even if the original provider observations are exchangeable.
   Percentile scaling does not establish exchangeability of the resulting scores.

Run after ``src.model.supervised`` and ``src.eval.labels``::

    python -m src.eval.posthoc
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from src.eval.metrics import paired_bootstrap, roc_auc
from src.eval.leakage import require_passed_audit
from src.features.build import YEAR_COL, build_features
from src.model.supervised import CANDIDATES, cross_validate, supervised_features

PROCESSED = Path("data/processed")
PRIMARY = "hgb_depth3"
TARGET_RECALLS = (0.5, 0.8, 0.9)

RF = make_pipeline(
    SimpleImputer(strategy="median", add_indicator=True),
    RandomForestClassifier(
        n_estimators=300, min_samples_leaf=50, max_features="sqrt", max_samples=0.1,
        class_weight="balanced_subsample", n_jobs=-1, random_state=0,
    ),
)


def percentile_within(scores: np.ndarray) -> np.ndarray:
    """Share of the run's providers scoring strictly below each one, plus half the ties, in [0, 1]."""
    return (rankdata(scores, method="average") - 0.5) / len(scores)


def oof_positive_percentiles(X: pd.DataFrame, y: np.ndarray, estimator, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Percentile of each train positive among its validation fold, from a model fitted without that fold."""
    out = []
    for tr, va in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y):
        p = clone(estimator).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
        out.append(percentile_within(p)[y[va] == 1])
    return np.sort(np.concatenate(out))


def workload_threshold(sorted_positive_pct: np.ndarray, target_recall: float) -> float:
    """OOF order-statistic heuristic for a nominal recall target; no coverage claim."""
    sorted_positive_pct = np.asarray(sorted_positive_pct, dtype=float)
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    if (sorted_positive_pct.ndim != 1 or len(sorted_positive_pct) == 0
            or not np.isfinite(sorted_positive_pct).all()
            or (sorted_positive_pct < 0).any() or (sorted_positive_pct > 1).any()
            or (np.diff(sorted_positive_pct) < 0).any()):
        raise ValueError("positive percentiles must be nonempty, finite, sorted and in [0, 1]")
    alpha = 1 - target_recall
    k = math.floor(round(alpha * (len(sorted_positive_pct) + 1), 9))  # round: 1 - 0.9 is 0.0999... in floats
    return 0.0 if k == 0 else float(sorted_positive_pct[k - 1])


def _load(processed: Path, year: int, labels_file: str):
    feats = build_features(pd.read_parquet(processed / "partb.parquet"))
    labels = pd.read_parquet(processed / labels_file)
    X = supervised_features(feats[feats[YEAR_COL] == year])
    y_map = labels.assign(npi=labels["npi"].astype("string")).set_index("npi")["y"]
    X = X[X.index.isin(y_map.index)]
    return X, y_map.reindex(X.index).to_numpy(dtype=int)


def frozen_scores(processed: Path, index: pd.Index) -> np.ndarray:
    """Use the original primary predictions, not an unchecked new full-data refit."""
    frame = pd.read_parquet(processed / "scores_2024_supervised.parquet")
    if set(frame["model"].unique()) != {PRIMARY}:
        raise ValueError(f"post-hoc comparison requires the frozen {PRIMARY} predictions")
    scores = frame.assign(Rndrng_NPI=frame["Rndrng_NPI"].astype("string")).set_index("Rndrng_NPI")["score"]
    if scores.index.has_duplicates or not index.isin(scores.index).all():
        raise ValueError("frozen predictions must uniquely cover the eligible test cohort")
    aligned = scores.reindex(index).to_numpy(dtype=float)
    if not np.isfinite(aligned).all():
        raise ValueError("frozen predictions contain missing or non-finite scores")
    return aligned


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Post-hoc RF robustness check and exploratory recall/workload calibration.")
    ap.add_argument("--processed", type=Path, default=PROCESSED)
    ap.add_argument("--out", type=Path, default=Path("reports/posthoc.md"))
    args = ap.parse_args(argv)
    require_passed_audit(args.processed)

    X_tr, y_tr = _load(args.processed, 2022, "labels_train_primary.parquet")
    X_te, y_te = _load(args.processed, 2024, "labels_test_primary.parquet")
    lines = ["# Post-hoc analyses (after E5)", "",
             "Generated by `python -m src.eval.posthoc`; do not edit by hand. The frozen primary model "
             f"(`{PRIMARY}`, #15) and its selection rule are unchanged. **Anything using test labels here is post-hoc.**"]

    # 1. Random forest
    t0 = time.perf_counter()
    (rf_cv,) = cross_validate(X_tr, y_tr, candidates={"random_forest": RF})
    rf = clone(RF).fit(X_tr, y_tr)
    s_rf, s_hgb = rf.predict_proba(X_te)[:, 1], frozen_scores(args.processed, X_te.index)
    bs = paired_bootstrap(s_rf, s_hgb, y_te, n=10_000, seed=0, ties="pessimistic").set_index(["metric", "comparison"])
    ci = lambda m, c: "{:.3f} [{:.3f}, {:.3f}]".format(*bs.loc[(m, c), ["estimate", "ci_low", "ci_high"]])  # noqa: E731
    print(f"RF CV AUC {rf_cv.auc_mean:.3f} ± {rf_cv.auc_sd:.3f}; test AUC {roc_auc(s_rf, y_te):.3f} "
          f"vs frozen {roc_auc(s_hgb, y_te):.3f} ({time.perf_counter() - t0:.0f}s)")
    lines += ["", "## 1. Random forest (robustness check)", "",
              "Class-weighted random forest (300 trees, min leaf 50, 10% of rows per tree, median imputation). "
              "Same features and CV folds as #15 (repeated stratified 5-fold, 3 repeats, train only).", "",
              "| | Train CV AUC (mean ± sd) | Test AUC [95% CI] (post-hoc) | Test Recall@1% |", "|---|---|---|---|",
              f"| Random forest | {rf_cv.auc_mean:.3f} ± {rf_cv.auc_sd:.3f} | {ci('roc_auc', 'a')} | {bs.loc[('recall_at_1pct', 'a'), 'estimate']:.3f} |",
              f"| `{PRIMARY}` (frozen primary, CV from #15) | 0.724 ± 0.044 | {ci('roc_auc', 'b')} | {bs.loc[('recall_at_1pct', 'b'), 'estimate']:.3f} |",
              "", f"Paired ΔAUC (RF − frozen) = {ci('roc_auc', 'a_minus_b')}. "
              f"Under the #15 rule (best CV AUC, ties within 0.005 go to the simpler model) the RF "
              f"{'would' if rf_cv.auc_mean > 0.724 + 0.005 else 'would not'} have been chosen."]

    # 2. Exploratory workload calibration for the frozen model
    pos_pct = oof_positive_percentiles(X_tr, y_tr, CANDIDATES[PRIMARY])
    test_pct = percentile_within(s_hgb)[y_te == 1]
    lines += ["", "## 2. Exploratory recall/workload calibration (frozen model)", "",
              f"Calibration: out-of-fold percentiles of the {len(pos_pct)} train positives (5-fold, train only). "
              "Threshold = the ⌊α(n+1)⌋-th smallest percentile. Approximate review share = 1 minus threshold; ties can change the realised share. "
              "Realised test recall = share of the 51 test positives above the same percentile (post-hoc check).", "",
              "| Nominal recall target (not guaranteed) | Percentile threshold | Approximate review share | ≈ Providers in CY2024 | Realised test recall |",
              "|---|---|---|---|---|"]
    for r in TARGET_RECALLS:
        t = workload_threshold(pos_pct, r)
        realised = float(np.mean(test_pct >= t))
        lines.append(f"| {r:.0%} | {t:.3f} | {1 - t:.1%} | {round((1 - t) * len(s_hgb)):,} | {realised:.1%} |")
        print(f"recall {r:.0%}: review {1 - t:.1%} of providers; realised test recall {realised:.1%}")
    lines += ["", "Caveats: this is an exploratory OOF calibration, not split conformal. It pools scores from "
              "different fold models and fold populations, then applies the threshold to a full-data refit. "
              "There is no established finite-sample recall guarantee for this procedure. Year drift can "
              "further change recall. Realised test recall describes this one cohort; it does not validate "
              "a coverage guarantee. The approximate review share also ignores score ties."]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
