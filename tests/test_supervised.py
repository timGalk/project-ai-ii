"""Synthetic-data tests for src.model.supervised (no real CMS/LEIE data)."""

import numpy as np
import pandas as pd
import pytest

from src.features.build import ENTITY_COL, NPI_COL, SPECIALTY_COL, YEAR_COL, build_features
from src.model.peer_z import MODEL_FEATURES
from src.model.supervised import CVResult, Z_CLIP, _logreg, cross_validate, main, select, supervised_features, training_data


def partb(year, n=400, seed=0, risky=()):
    """Part B rows for one year; providers listed in ``risky`` bill ~3x more per beneficiary."""
    rng = np.random.default_rng(seed + year)
    rows = []
    for i in range(n):
        npi = f"1{i:09d}"
        boost = 3.0 if npi in risky else 1.0
        benes = float(rng.integers(20, 400))
        rows.append({
            NPI_COL: npi, YEAR_COL: year, SPECIALTY_COL: "DERMATOLOGY" if i % 2 else "CARDIOLOGY",
            ENTITY_COL: "O" if i % 50 == 0 else "I",
            "Tot_Benes": benes, "Tot_Srvcs": benes * rng.uniform(2, 4) * boost,
            "Tot_Sbmtd_Chrg": benes * rng.uniform(300, 500), "Tot_Mdcr_Alowd_Amt": benes * rng.uniform(100, 150),
            "Tot_Mdcr_Pymt_Amt": benes * rng.uniform(80, 120) * boost,
            "Tot_Mdcr_Stdzd_Amt": benes * rng.uniform(80, 120) * boost,
            "Drug_Mdcr_Pymt_Amt": 0.0 if rng.random() < 0.75 else benes * rng.uniform(1, 20),
            "Bene_Avg_Risk_Scre": rng.uniform(0.8, 2.5),
        })
    return pd.DataFrame(rows)


RISKY = {f"1{i:09d}" for i in range(0, 400, 10)}  # 40 positives


def test_test_year_perturbations_do_not_change_fitted_train_predictions():
    billing = pd.concat([partb(2022, risky=RISKY), partb(2024)], ignore_index=True)
    labels = pd.DataFrame({"npi": [f"1{i:09d}" for i in range(400)], "feature_year": 2022})
    labels["y"] = labels.npi.isin(RISKY).astype(int)
    x1, y1 = training_data(billing, labels)
    altered = billing.copy()
    altered.loc[altered.year.eq(2024), "Tot_Benes"] *= 1000
    altered.loc[altered.year.eq(2024), "Tot_Mdcr_Stdzd_Amt"] *= 1000
    x2, y2 = training_data(altered, labels)
    pd.testing.assert_frame_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)
    p1 = _logreg(0.1).fit(x1, y1).predict_proba(x1)
    p2 = _logreg(0.1).fit(x2, y2).predict_proba(x1)
    np.testing.assert_allclose(p1, p2)


def test_features_columns_index_and_clipping():
    feats = build_features(partb(2022))
    X = supervised_features(feats)
    assert X.index.name == NPI_COL and X.index.tolist() == feats[NPI_COL].tolist()
    for f in MODEL_FEATURES:
        assert f"log_{f}" in X and f"z_{f}" in X
        assert X[f"z_{f}"].abs().max() <= Z_CLIP
    assert {"log_Tot_Benes", "log_Tot_Mdcr_Pymt_Amt", "drug_pymt_share", "is_org"} <= set(X.columns)
    assert X["is_org"].sum() == 8


def test_features_refuse_mixed_years():
    feats = build_features(pd.concat([partb(2022), partb(2024)]))
    with pytest.raises(ValueError, match="one year"):
        supervised_features(feats)


def test_peer_z_is_same_year_so_a_uniform_price_change_does_not_move_z():
    base = partb(2024)
    inflated = base.copy()
    inflated[["Tot_Mdcr_Pymt_Amt", "Tot_Mdcr_Stdzd_Amt"]] *= 2.7  # e.g. vaccine price change
    z1 = supervised_features(build_features(base))["z_stdzd_pymt_per_bene"]
    z2 = supervised_features(build_features(inflated))["z_stdzd_pymt_per_bene"]
    np.testing.assert_allclose(z1, z2)


def test_select_prefers_simpler_candidate_within_tolerance():
    res = [CVResult("simple", 0.600, 0.0, 0.0, 0.0), CVResult("complex", 0.604, 0.0, 0.0, 0.0)]
    assert select(res) == "simple"
    res[1] = CVResult("complex", 0.62, 0.0, 0.0, 0.0)
    assert select(res) == "complex"


def test_cross_validation_finds_injected_signal():
    feats = build_features(partb(2022, risky=RISKY))
    X = supervised_features(feats)
    y = X.index.isin(RISKY).astype(int)
    (r,) = cross_validate(X, y, candidates={"lr": _logreg(1.0)}, n_repeats=1)
    assert r.auc_mean > 0.8


def test_cli_trains_on_train_labels_only_and_scores_test_year(tmp_path):
    src = tmp_path / "partb.parquet"
    pd.concat([partb(2022, risky=RISKY), partb(2024, risky=RISKY)]).to_parquet(src, index=False)
    labels = pd.DataFrame({"npi": [f"1{i:09d}" for i in range(400)], "feature_year": 2022})
    labels["y"] = labels["npi"].isin(RISKY).astype("int8")
    labels = labels.iloc[1:]  # a provider dropped by E2 (prior exclusion) must not crash training
    lab = tmp_path / "labels.parquet"
    labels.to_parquet(lab, index=False)
    out, rep = tmp_path / "scores.parquet", tmp_path / "cv.md"
    main(["--partb", str(src), "--labels", str(lab), "--out", str(out), "--cv-report", str(rep)])
    scores = pd.read_parquet(out)
    assert len(scores) == 400 and (scores[YEAR_COL] == 2024).all()
    assert scores["score"].is_monotonic_decreasing
    top40 = set(scores.head(40)[NPI_COL])
    assert len(top40 & RISKY) > 20  # signal carries over to the test year
    assert "No test labels are used" in rep.read_text()


def test_cli_rejects_non_train_labels(tmp_path):
    src = tmp_path / "partb.parquet"
    pd.concat([partb(2022), partb(2024)]).to_parquet(src, index=False)
    lab = tmp_path / "labels.parquet"
    pd.DataFrame({"npi": ["1000000000"], "feature_year": [2024], "y": [1]}).to_parquet(lab, index=False)
    with pytest.raises(SystemExit):
        main(["--partb", str(src), "--labels", str(lab), "--out", str(tmp_path / "s.parquet"),
              "--cv-report", str(tmp_path / "cv.md")])
