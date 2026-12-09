"""Failure handling and report labeling; mocked SHAP is not a TreeSHAP validation."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from src.model.explain import aggregate_report, shap_reasons


@pytest.fixture
def small_model():
    x = pd.DataFrame({"log_srvcs_per_bene": [np.nan, 1., 2., 3., 4., 5.] * 10,
                      "log_markup": [1., 2., 3., 1., 2., 3.] * 10})
    y = np.array([1, 0, 0, 1, 1, 1] * 10)
    return HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=2).fit(x, y), x


def test_nonfinite_shap_cannot_pass_additivity_check(small_model, monkeypatch):
    model, x = small_model
    fake = SimpleNamespace(expected_value=[0.], shap_values=lambda _: np.full(x.shape, np.nan))
    monkeypatch.setitem(sys.modules, "shap", SimpleNamespace(TreeExplainer=lambda *a, **k: fake))
    with pytest.raises(RuntimeError, match="non-finite"):
        shap_reasons(model, x, n_reasons=1)


def test_missing_feature_is_not_described_as_equal_to_median(small_model, monkeypatch):
    model, x = small_model
    raw = model.decision_function(x)
    base = float(raw.min() - 1)
    contributions = np.column_stack([raw - base, np.zeros(len(x))])
    fake = SimpleNamespace(expected_value=[base], shap_values=lambda _: contributions)
    monkeypatch.setitem(sys.modules, "shap", SimpleNamespace(TreeExplainer=lambda *a, **k: fake))
    reasons = shap_reasons(model, x, n_reasons=1)
    assert "is missing" in reasons.iloc[0].reason_1_detail
    assert "equal to" not in reasons.iloc[0].reason_1_detail


def test_report_respects_requested_share_and_year():
    top = pd.DataFrame({"reason_1": ["log_srvcs_per_bene"] * 10,
                        "reason_2": [pd.NA] * 10, "reason_3": [pd.NA] * 10,
                        "Rndrng_Prvdr_Type": ["INTERNAL MEDICINE"] * 10})
    report = aggregate_report(top, 200, top_share=0.05, test_year=2025)
    assert "top 5%" in report and "eligible CY2025" in report
    assert "top 1%" not in report
