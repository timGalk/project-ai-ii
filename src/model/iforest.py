"""Isolation Forest sanity check for the peer z-score (PLAN §7: check only, not the MVP).

Fitted on the train year with the same transformed features as the peer z-score.
Missing values are filled with the **train** medians. Scores are averaged over
several seeds, because a single forest is unstable (R6: top-2% Jaccard 0.73–0.79).
Higher = more anomalous. Unlike the peer z-score this is two-sided and not
peer-adjusted, so compare it by rank overlap, not by explanations.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.features.build import NPI_COL
from src.model.peer_z import LOG_FEATURES, MODEL_FEATURES, transform_features


def isolation_forest_scores(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str] = MODEL_FEATURES,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_estimators: int = 200,
) -> pd.Series:
    """Mean anomaly score over ``seeds``, one value per ``test`` row, indexed by NPI."""
    if not seeds:
        raise ValueError("seeds must not be empty")
    X_train = transform_features(train, features, LOG_FEATURES)
    fill = X_train.median()
    X_train = X_train.fillna(fill).to_numpy()
    X_test = transform_features(test, features, LOG_FEATURES).fillna(fill).to_numpy()

    total = np.zeros(len(X_test))
    for seed in seeds:
        forest = IsolationForest(n_estimators=n_estimators, random_state=seed).fit(X_train)
        total += -forest.score_samples(X_test)
    index = pd.Index(test[NPI_COL].astype("string").to_numpy(), name=NPI_COL)
    return pd.Series(total / len(seeds), index=index, name="iforest")
