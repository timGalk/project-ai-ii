"""Synthetic-data tests for src.model.explain (no real CMS data)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.model.explain import aggregate_report, shap_reasons
from src.model.supervised import _logreg


@pytest.fixture
def fitted():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "log_srvcs_per_bene": rng.normal(1.0, 0.4, 3000),
        "log_markup": rng.normal(1.0, 0.3, 3000),
        "drug_pymt_share": np.where(rng.random(3000) < 0.75, 0.0, rng.uniform(0, 0.4, 3000)),
        "log_Tot_Benes": rng.normal(4.5, 1.0, 3000),
    }, index=pd.Index([f"1{i:09d}" for i in range(3000)], name="Rndrng_NPI"))
    X.iloc[::40, 0] = np.nan  # missing values must still explain exactly
    y = ((X["log_srvcs_per_bene"].fillna(1.0) > 1.6) & (rng.random(3000) < 0.5)).astype(int).to_numpy()
    model = HistGradientBoostingClassifier(max_depth=3, max_iter=60, class_weight="balanced", random_state=0).fit(X, y)
    return model, X


def test_shap_values_add_up_to_the_model_output(fitted):
    model, X = fitted
    out = shap_reasons(model, X.iloc[:300], reference=X)
    total = out[[c for c in out if c.startswith("shap_") and c != "shap_base"]].sum(axis=1) + out["shap_base"]
    np.testing.assert_allclose(total, model.decision_function(X.iloc[:300]), atol=1e-8)
    assert out.index.equals(X.index[:300])


def test_reasons_are_positive_contributions_in_descending_order(fitted):
    model, X = fitted
    out = shap_reasons(model, X.iloc[:300], reference=X)
    shap_cols = {c.removeprefix("shap_"): c for c in out if c.startswith("shap_") and c != "shap_base"}
    for _, row in out.iterrows():
        vals = [row[shap_cols[row[f"reason_{k}"]]] for k in (1, 2, 3) if pd.notna(row[f"reason_{k}"])]
        assert all(v > 0 for v in vals) and vals == sorted(vals, reverse=True)


def test_details_use_real_units_and_cohort_median(fitted):
    model, X = fitted
    out = shap_reasons(model, X.iloc[:300], reference=X)
    row = out[out["reason_1"] == "log_srvcs_per_bene"].iloc[0]
    med = np.exp(np.nanmedian(X["log_srvcs_per_bene"]))
    assert f"median {med:.3g}" in row["reason_1_detail"]  # exp() of the cohort median, not the log value
    assert ("higher than" in row["reason_1_detail"]) or ("lower than" in row["reason_1_detail"])


def test_non_tree_model_is_rejected(fitted):
    _, X = fitted
    lr = _logreg(1.0).fit(X.fillna(0), np.r_[np.ones(10), np.zeros(len(X) - 10)].astype(int))
    with pytest.raises(TypeError):
        shap_reasons(lr, X)


def test_aggregate_report_has_no_identifiers_and_suppresses_small_groups(fitted):
    model, X = fitted
    out = shap_reasons(model, X.iloc[:300], reference=X)
    top = out.assign(Rndrng_Prvdr_Type=["DERMATOLOGY"] * 295 + ["RARE SPECIALTY"] * 5)
    md = aggregate_report(top, n_cohort=3000, min_group=10)
    assert not any(npi in md for npi in X.index[:300])
    assert "RARE SPECIALTY" not in md and "other (groups < 10)" in md
