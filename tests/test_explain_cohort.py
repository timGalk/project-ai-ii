"""Explanation cohort and reproduction checks, independent of the SHAP package."""

import numpy as np
import pandas as pd
import pytest

from src.model.explain import eligible_scores, verify_saved_scores


def test_missing_saved_provider_cannot_be_ignored_as_nan():
    scores = pd.Series([0.9, 0.1], index=["a", "b"])
    assert verify_saved_scores(scores, scores.iloc[::-1]) == 0
    with pytest.raises(ValueError, match="uniquely cover"):
        verify_saved_scores(scores, scores.iloc[:1])
    with pytest.raises(ValueError, match="uniquely cover"):
        verify_saved_scores(scores, pd.Series([0.9, np.nan], index=scores.index))
    with pytest.raises(ValueError, match="does not reproduce"):
        verify_saved_scores(scores, scores + 0.01)


def test_high_scoring_prior_exclusion_is_not_in_explanation_cohort():
    scores = pd.Series([0.99, 0.8, 0.2], index=["excluded", "eligible_a", "eligible_b"])
    cohort = pd.DataFrame({"npi": ["eligible_a", "eligible_b"], "feature_year": [2024, 2024]})
    out = eligible_scores(scores, cohort, 2024)
    assert list(out.index) == ["eligible_a", "eligible_b"]
    assert out.iloc[0] == 0.8
    # Target values cannot affect eligibility or ranking.
    pd.testing.assert_series_equal(out, eligible_scores(scores, cohort.assign(y=[1, 0]), 2024))
    with pytest.raises(ValueError, match="cohort"):
        eligible_scores(scores, cohort.assign(feature_year=2022), 2024)
