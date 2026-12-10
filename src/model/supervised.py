"""Supervised risk model trained on LEIE weak labels (CY2022 features -> 2023-24 exclusions).

Train-only protocol (no test labels anywhere in this module):

1. Features per provider-year (:func:`supervised_features`), each computed within
   its own year, so CMS price changes between 2022 and 2024 (e.g. vaccines, where
   the median payment per beneficiary of centralised flu billers rose ~2.7x) don't
   shift the test year:
   * log of the five per-unit ratios (``MODEL_FEATURES``)
   * their robust peer z-scores against **same-year** specialty peers (no labels used),
     clipped to [-10, 10]
   * log volume (beneficiaries, services, Medicare payment), drug payment share,
     and an organisation flag
2. Candidates (:data:`CANDIDATES`): L2 logistic regressions and one shallow,
   heavily regularised gradient-boosted tree model, all class-weighted.
3. Selection: repeated stratified 5-fold CV ROC-AUC on the **train year only**.
   The best mean AUC wins, and a tie within 0.005 goes to the simpler model
   (candidates are listed simplest first).
4. The winner is refit on all of train and scores the test year once.

CLI (after D2 + E2)::

    python -m src.model.supervised --partb data/processed/partb.parquet \\
        --labels data/processed/labels_train_primary.parquet \\
        --out data/processed/scores_2024_supervised.parquet --cv-report reports/supervised_cv.md
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build import ENTITY_COL, NPI_COL, YEAR_COL, build_features
from src.model.peer_z import MODEL_FEATURES, PeerZModel

Z_CLIP = 10.0
TIE_TOLERANCE = 0.005


def supervised_features(feats: pd.DataFrame) -> pd.DataFrame:
    """Model matrix for one year of ``build_features`` output (same row order, NPI index).

    Peer z-scores are fitted on the same year's providers. They use features only,
    never labels, so this is a per-year normalisation, not a fit to the target.
    """
    if feats[YEAR_COL].nunique() != 1:
        raise ValueError("supervised_features expects exactly one year at a time")
    feats = feats.reset_index(drop=True)
    peer = PeerZModel(z_cap=None).fit(feats).score(feats)

    X = pd.DataFrame(index=pd.Index(feats[NPI_COL].astype("string").to_numpy(), name=NPI_COL))
    for f in MODEL_FEATURES:
        x = feats[f].to_numpy(dtype="float64")
        X[f"log_{f}"] = np.log(np.where(x > 0, x, np.nan))
        X[f"z_{f}"] = np.clip(peer[f"z_{f}"].to_numpy(), -Z_CLIP, Z_CLIP)
    for col in ("Tot_Benes", "Tot_Srvcs", "Tot_Mdcr_Pymt_Amt"):
        X[f"log_{col}"] = np.log1p(feats[col].clip(lower=0).to_numpy(dtype="float64"))
    X["drug_pymt_share"] = feats["drug_pymt_share"].to_numpy(dtype="float64")
    X["is_org"] = (feats[ENTITY_COL] == "O").to_numpy(dtype="float64")
    return X


def training_data(partb: pd.DataFrame, labels: pd.DataFrame, train_year: int = 2022):
    """Prepare training inputs without using billing rows from any other year.

    The label file must contain only the configured training cohort. Peer
    normalization uses that year's feature population, including unlabelled rows.
    """
    if set(labels["feature_year"].unique()) != {train_year}:
        raise ValueError(f"--labels must be the CY{train_year} train split")
    if labels["npi"].astype("string").duplicated().any() or not labels["y"].isin([0, 1]).all():
        raise ValueError("train labels must have unique NPIs and binary targets")
    feats = build_features(partb.loc[partb[YEAR_COL] == train_year])
    X = supervised_features(feats)
    y_map = labels.assign(npi=labels["npi"].astype("string")).set_index("npi")["y"]
    if not y_map.index.isin(X.index).all():
        raise ValueError("train labels contain providers missing from the training feature year")
    X = X[X.index.isin(y_map.index)]
    return X, y_map.reindex(X.index).to_numpy(dtype=int)


def _logreg(c: float):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=2000),
    )


CANDIDATES: dict[str, object] = {
    "logreg_C0.01": _logreg(0.01),
    "logreg_C0.1": _logreg(0.1),
    "logreg_C1": _logreg(1.0),
    "hgb_depth3": HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=500,
        l2_regularization=1.0, class_weight="balanced", random_state=0,
    ),
}
"""Candidate models, simplest first (ties go to the earlier one)."""


@dataclass
class CVResult:
    name: str
    auc_mean: float
    auc_sd: float
    ap_mean: float
    seconds: float


def cross_validate(X: pd.DataFrame, y: np.ndarray, candidates=None, n_splits=5, n_repeats=3, seed=0) -> list[CVResult]:
    """Repeated stratified K-fold ROC-AUC and average precision for each candidate, on train only."""
    candidates = CANDIDATES if candidates is None else candidates
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    folds = list(cv.split(X, y))
    results = []
    for name, est in candidates.items():
        start, aucs, aps = time.perf_counter(), [], []
        for tr, va in folds:
            model = clone(est).fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[va])[:, 1]
            aucs.append(roc_auc_score(y[va], p))
            aps.append(average_precision_score(y[va], p))
        results.append(CVResult(name, float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(aps)), time.perf_counter() - start))
    return results


def select(results: list[CVResult]) -> str:
    """Best mean CV AUC; within TIE_TOLERANCE of the best, the earliest (simplest) candidate."""
    best = max(r.auc_mean for r in results)
    return next(r.name for r in results if r.auc_mean >= best - TIE_TOLERANCE)


def _cv_report(results, chosen, n_train, n_pos, args) -> str:
    lines = [
        "# Supervised model: cross-validation on the train year",
        "",
        f"Generated by `python -m src.model.supervised`. Train = CY{args.train_year} features, labels from "
        f"`{args.labels}` ({n_pos} positives / {n_train:,} providers). Repeated stratified 5-fold CV, 3 repeats. "
        "**No test labels are used.**",
        "",
        "| Candidate | CV AUC (mean ± sd) | CV average precision | Time (s) |",
        "|---|---|---|---:|",
    ]
    for r in results:
        mark = " **(chosen)**" if r.name == chosen else ""
        lines.append(f"| `{r.name}`{mark} | {r.auc_mean:.3f} ± {r.auc_sd:.3f} | {r.ap_mean:.5f} | {r.seconds:.0f} |")
    lines += ["", f"Rule: best mean AUC, ties within {TIE_TOLERANCE} go to the simpler candidate. "
              f"Base rate = {n_pos / n_train:.6f} (the average precision of a random ranking)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the supervised model on the train year and score the test year.")
    ap.add_argument("--partb", type=Path, default=Path("data/processed/partb.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/processed/labels_train_primary.parquet"))
    ap.add_argument("--train-year", type=int, default=2022)
    ap.add_argument("--test-year", type=int, default=2024)
    ap.add_argument("--out", type=Path, default=Path("data/processed/scores_2024_supervised.parquet"))
    ap.add_argument("--cv-report", type=Path, default=Path("reports/supervised_cv.md"))
    args = ap.parse_args(argv)

    partb = pd.read_parquet(args.partb)
    labels = pd.read_parquet(args.labels)
    try:
        X_train, y = training_data(partb, labels, args.train_year)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    results = cross_validate(X_train, y)
    chosen = select(results)
    for r in results:
        print(f"{r.name:14s} CV AUC {r.auc_mean:.3f} ± {r.auc_sd:.3f}  AP {r.ap_mean:.5f}  ({r.seconds:.0f}s)")
    print(f"chosen: {chosen}")

    model = clone(CANDIDATES[chosen]).fit(X_train, y)
    test = build_features(partb[partb[YEAR_COL] == args.test_year])
    X_test = supervised_features(test)
    scores = pd.DataFrame({NPI_COL: X_test.index.to_numpy(), YEAR_COL: args.test_year,
                           "score": model.predict_proba(X_test)[:, 1], "model": chosen})
    scores = scores.sort_values("score", ascending=False, kind="stable")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(args.out, index=False)
    args.cv_report.parent.mkdir(parents=True, exist_ok=True)
    args.cv_report.write_text(_cv_report(results, chosen, len(y), int(y.sum()), args))
    print(f"scored {len(scores):,} CY{args.test_year} providers -> {args.out}")


if __name__ == "__main__":
    main()
