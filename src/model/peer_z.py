"""M4 model: composite robust peer-group z-score (MVP, PLAN §7).

For each feature, a provider is compared with peers of the same specialty
(``Rndrng_Prvdr_Type``) using a robust z-score::

    z_f = (x_f - median_peers_f) / (1.4826 * MAD_peers_f)

The risk score keeps only the upper tail (being *above* peers is suspicious,
being below is not) and averages over features::

    score = mean_f( min(max(z_f, 0), z_cap) )      # missing feature -> 0

Because the score is a plain sum of per-feature terms, each term
``contrib_<f> = clip(z_f) / n_features`` is that feature's exact share of the
score (its SHAP value up to the constant baseline), and the top-3 contributions
are the provider's reasons (M5).

Features: the five per-unit ratios in :data:`MODEL_FEATURES`. ``drug_pymt_share``
is computed by M3 but left out of the model: on CY2022, 76% of providers bill no
Part B drugs, so its MAD is 0 in 80 of 97 specialties and nationally, and where
it isn't, the MAD is tiny and z hits the cap (Jakub's D2 check, PR #9).

Which year the peer statistics come from (``--peer-year``, lead decision 9 Dec):

* ``scored`` (default): peers from the **same year** that is scored. CMS price
  changes between years (e.g. vaccines: the median payment per beneficiary of
  centralised flu billers rose ~2.7x from 2022 to 2024) would otherwise push
  whole specialties "above peers"; with 2022 peers they filled 42% of the top 1%.
  This uses the test year's *features* only, never labels. It departs from the
  original "fit on train only" rule (PLAN §7, E4 B2), as the B2 note on
  same-year peer statistics allows.
* ``train``: peers from the train year (the original design), kept as a
  sensitivity check.

Peer fallback, per feature: specialty (>= ``min_peers`` train providers with a
value and a non-zero MAD) -> national entity type (``Rndrng_Prvdr_Ent_Cd``)
-> everyone. Specialties that are new in the test year (e.g. 2024 LPCs and
MFTs) therefore fall back instead of failing. ``peer_level`` reports the
coarsest level used for a row.

CLI (after D2)::

    python -m src.model.peer_z --partb data/processed/partb.parquet \\
        --test-year 2024 --out data/processed/scores_2024.parquet          # same-year peers
    python -m src.model.peer_z --peer-year train --out data/processed/scores_2024_trainpeers.parquet
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.baselines import MAD_SCALE
from src.features.build import ENTITY_COL, FEATURES, NPI_COL, SPECIALTY_COL, YEAR_COL, build_features

#: Features the model scores (see module docstring for why drug_pymt_share is excluded).
MODEL_FEATURES = tuple(f for f in FEATURES if f != "drug_pymt_share")

#: Ratio features modelled on the log scale (multiplicative deviations); shares stay linear.
LOG_FEATURES = frozenset(f for f in FEATURES if f != "drug_pymt_share")

LEVELS = ("group", "fallback", "global")
N_REASONS = 3


def transform_features(df: pd.DataFrame, features=MODEL_FEATURES, log_features=LOG_FEATURES) -> pd.DataFrame:
    """Feature matrix used by the model: log for ratio features (non-positive -> NaN)."""
    out = pd.DataFrame(index=df.index)
    for f in features:
        x = pd.to_numeric(df[f], errors="coerce").astype("float64")
        out[f] = np.log(x.where(x > 0)) if f in log_features else x
    return out


def _robust_stats(x: pd.Series, keys: pd.Series) -> pd.DataFrame:
    """Per-key count, median and scaled MAD of ``x`` (NaN values and keys ignored)."""
    valid = x.notna() & keys.notna()
    x, keys = x[valid], keys[valid]
    grouped = x.groupby(keys)
    median = grouped.median()
    mad = (x - keys.map(median)).abs().groupby(keys).median()
    return pd.DataFrame({"n": grouped.size(), "median": median, "scale": mad * MAD_SCALE})


@dataclass
class PeerZModel:
    """Robust peer z-score. Call :meth:`fit` on the train year, then :meth:`score`."""

    features: tuple[str, ...] = MODEL_FEATURES
    log_features: frozenset[str] = LOG_FEATURES
    min_peers: int = 30
    z_cap: float | None = 10.0
    group_col: str = SPECIALTY_COL
    fallback_col: str = ENTITY_COL
    stats_: dict[str, dict] = field(default_factory=dict, init=False, repr=False)

    def fit(self, train: pd.DataFrame) -> PeerZModel:
        """Fit per-feature medians/MADs on ``train`` only. Groups below ``min_peers`` or with MAD 0 are dropped."""
        if self.min_peers < 2:
            raise ValueError("min_peers must be >= 2")
        train = train.reset_index(drop=True)  # index alignment below needs a unique index
        X = transform_features(train, self.features, self.log_features)
        stats = {}
        for f in self.features:
            levels = {}
            for level, col in (("group", self.group_col), ("fallback", self.fallback_col)):
                s = _robust_stats(X[f], train[col])
                levels[level] = s[(s["n"] >= self.min_peers) & (s["scale"] > 0)]
            g = _robust_stats(X[f], pd.Series("all", index=train.index))
            if g.empty or not g["scale"].iloc[0] > 0:
                raise ValueError(f"feature {f!r} has no spread in the train data")
            levels["global"] = g.iloc[0]
            stats[f] = levels
        self.stats_ = stats
        return self

    def stats_frame(self) -> pd.DataFrame:
        """Fitted statistics as a tidy table (feature, level, key, n, median, scale) for reports."""
        self._check_fitted()
        rows = []
        for f, levels in self.stats_.items():
            for level in ("group", "fallback"):
                s = levels[level]
                rows += [{"feature": f, "level": level, "key": k, **s.loc[k].to_dict()} for k in s.index]
            rows.append({"feature": f, "level": "global", "key": "all", **levels["global"].to_dict()})
        return pd.DataFrame(rows, columns=["feature", "level", "key", "n", "median", "scale"])

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score ``df`` with the fitted stats.

        Returns one row per input row (same order) with ``Rndrng_NPI``, ``year``,
        ``score``, ``peer_level``, ``z_<f>`` (signed z, NaN if the feature is
        missing), ``contrib_<f>`` (sums to ``score``) and ``reason_1..3``
        (feature names, ``<NA>`` when fewer than 3 features are above peers).
        """
        self._check_fitted()
        df = df.reset_index(drop=True)
        X = transform_features(df, self.features, self.log_features)
        out = pd.DataFrame({NPI_COL: df[NPI_COL].to_numpy(), YEAR_COL: df[YEAR_COL].to_numpy()})
        worst_level = np.zeros(len(df), dtype=np.int64)
        contribs = np.zeros((len(df), len(self.features)))

        for j, f in enumerate(self.features):
            levels = self.stats_[f]
            center = pd.Series(np.nan, index=df.index)
            scale = pd.Series(np.nan, index=df.index)
            level_idx = pd.Series(len(LEVELS) - 1, index=df.index)
            for i, (level, col) in enumerate((("group", self.group_col), ("fallback", self.fallback_col))):
                todo = center.isna()
                keys = df.loc[todo, col]
                center[todo] = keys.map(levels[level]["median"]).to_numpy(dtype="float64")
                scale[todo] = keys.map(levels[level]["scale"]).to_numpy(dtype="float64")
                level_idx[todo & center.notna()] = i
            todo = center.isna()
            center[todo] = levels["global"]["median"]
            scale[todo] = levels["global"]["scale"]

            z = ((X[f] - center) / scale).to_numpy()
            out[f"z_{f}"] = z
            clipped = np.clip(np.nan_to_num(z, nan=0.0), 0.0, self.z_cap if self.z_cap is not None else np.inf)
            contribs[:, j] = clipped / len(self.features)
            # Only features with a value count towards peer_level.
            has_value = X[f].notna().to_numpy()
            worst_level = np.where(has_value, np.maximum(worst_level, level_idx.to_numpy()), worst_level)

        out.insert(2, "score", contribs.sum(axis=1))
        out.insert(3, "peer_level", np.asarray(LEVELS, dtype=object)[worst_level])
        for j, f in enumerate(self.features):
            out[f"contrib_{f}"] = contribs[:, j]

        order = np.argsort(-contribs, axis=1, kind="stable")[:, :N_REASONS]
        names = np.asarray(self.features, dtype=object)[order]
        positive = np.take_along_axis(contribs, order, axis=1) > 0
        for k in range(N_REASONS):
            out[f"reason_{k + 1}"] = pd.array(np.where(positive[:, k], names[:, k], None), dtype="string")
        return out

    def _check_fitted(self) -> None:
        if not self.stats_:
            raise RuntimeError("PeerZModel is not fitted; call fit(train) first")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score the test year against specialty peers (same-year by default).")
    ap.add_argument("--partb", type=Path, default=Path("data/processed/partb.parquet"))
    ap.add_argument("--train-year", type=int, default=2022)
    ap.add_argument("--test-year", type=int, default=2024)
    ap.add_argument("--peer-year", choices=("scored", "train"), default="scored",
                    help="year the peer medians/MADs come from (default: the scored year)")
    ap.add_argument("--out", type=Path, default=Path("data/processed/scores_2024.parquet"))
    args = ap.parse_args(argv)

    feats = build_features(pd.read_parquet(args.partb))
    train = feats[feats[YEAR_COL] == args.train_year]
    test = feats[feats[YEAR_COL] == args.test_year]
    if train.empty or test.empty:
        raise SystemExit(f"no rows for train year {args.train_year} or test year {args.test_year}")

    peers = test if args.peer_year == "scored" else train
    model = PeerZModel().fit(peers)
    scores = model.score(test).sort_values("score", ascending=False, kind="stable")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(args.out, index=False)
    model.stats_frame().to_csv(args.out.with_name(args.out.stem + "_fitted_stats.csv"), index=False)
    peer_year = args.test_year if args.peer_year == "scored" else args.train_year
    print(f"scored {len(scores):,} providers (CY{args.test_year}) against CY{peer_year} peers ({len(peers):,})")
    print(scores["peer_level"].value_counts().to_string())


if __name__ == "__main__":
    main()
