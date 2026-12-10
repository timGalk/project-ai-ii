"""Tests for the model pickle export's verification step."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.model.export import verify


def _fixture():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]}, index=pd.Index(["1000000001", "1000000002", "1000000003",
                                                                     "1000000004"], name="Rndrng_NPI"))
    model = LogisticRegression().fit(X, [0, 0, 1, 1])
    saved = pd.DataFrame({"Rndrng_NPI": X.index[::-1], "score": model.predict_proba(X)[::-1, 1]})
    return model, X, saved


def test_verify_matches_by_npi_not_row_order():
    model, X, saved = _fixture()
    assert verify(model, X, saved) == 0.0


def test_verify_reports_score_gap():
    model, X, saved = _fixture()
    saved.loc[0, "score"] += 0.25
    assert np.isclose(verify(model, X, saved), 0.25)


def test_verify_rejects_different_providers():
    model, X, saved = _fixture()
    assert verify(model, X, saved.iloc[1:]) == float("inf")
    saved.loc[0, "Rndrng_NPI"] = "1999999999"
    assert verify(model, X, saved) == float("inf")
