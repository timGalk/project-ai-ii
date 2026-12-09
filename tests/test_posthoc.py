"""Tests for the conformal helpers in src.eval.posthoc (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from src.eval.posthoc import conformal_threshold, oof_positive_percentiles, percentile_within
from src.model.supervised import _logreg


def test_percentile_within_is_scale_free_and_handles_ties():
    s = np.array([1.0, 2.0, 2.0, 10.0])
    np.testing.assert_allclose(percentile_within(s), [0.125, 0.5, 0.5, 0.875])
    np.testing.assert_allclose(percentile_within(s * 1000 + 7), percentile_within(s))


@pytest.mark.parametrize(
    ("target", "expected"),
    [(0.9, 0.10), (0.8, 0.20), (0.5, 0.50), (0.999, 0.0)],
)
def test_conformal_threshold_index(target, expected):
    pct = np.linspace(0.01, 0.99, 99)  # n = 99 -> k = floor((1 - target) * 100)
    assert conformal_threshold(pct, target) == pytest.approx(expected)


def test_conformal_threshold_covers_new_positives_on_exchangeable_data():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(400):
        cal = np.sort(rng.beta(5, 2, 85))  # positive percentiles, same distribution as new ones
        t = conformal_threshold(cal, 0.8)
        hits.append(rng.beta(5, 2) >= t)
    assert np.mean(hits) >= 0.8 - 0.04  # marginal coverage >= 80%, up to Monte Carlo noise


def test_oof_percentiles_one_per_positive_and_in_unit_interval():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    y = (X["a"] + rng.normal(scale=0.5, size=2000) > 2.2).astype(int).to_numpy()
    pct = oof_positive_percentiles(X, y, _logreg(1.0))
    assert len(pct) == y.sum()
    assert np.all((pct > 0) & (pct < 1)) and np.all(np.diff(pct) >= 0)
    assert np.median(pct) > 0.8  # the signal puts positives high
