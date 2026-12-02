"""E3 baselines for the provider fraud-risk ranking.

Every baseline takes a DataFrame with one row per provider (NPI) and returns a
``pandas.Series`` of scores indexed by NPI, where **higher = riskier**.

Interface contract (to reconcile with ``metrics.py``, E1):

* Index: NPI as pandas ``string`` dtype, named after the NPI column
  (default ``"Rndrng_NPI"``). Duplicate or missing NPIs raise ``ValueError``.
* Values: ``float64``. ``NaN`` means "no score" (e.g. too-small peer group,
  missing input). Baselines do **not** fill NaN; the metric code should rank
  NaN scores last (``sort_values(ascending=False, na_position="last")``) or
  the caller should fill them explicitly and say so in the report.
* Series ``name`` identifies the baseline (e.g. ``"random_seed0"``).
* The input DataFrame is never mutated.

Default column names come from CMS "Medicare Physician & Other Practitioners -
by Provider" (header of data/providers_2024.csv).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

NPI_COL = "Rndrng_NPI"
PAYMENT_COL = "Tot_Mdcr_Pymt_Amt"
SPECIALTY_COL = "Rndrng_Prvdr_Type"
STATE_COL = "Rndrng_Prvdr_State_Abrvtn"

#: Scale factor that makes MAD a consistent estimator of the normal std.
MAD_SCALE = 1.4826

_FALLBACKS = ("nan", "global")


def _npi_index(df: pd.DataFrame, npi_col: str) -> pd.Index:
    """Return a validated, string-typed NPI index for ``df``."""
    if npi_col not in df.columns:
        raise KeyError(f"NPI column {npi_col!r} not in DataFrame")
    npi = df[npi_col].astype("string").str.strip()
    if npi.isna().any() or (npi == "").any():
        raise ValueError(f"{npi_col!r} has missing/empty NPIs")
    if npi.duplicated().any():
        dups = npi[npi.duplicated()].unique()[:5].tolist()
        raise ValueError(f"Duplicate NPIs (expected one row per NPI): {dups}")
    return pd.Index(npi.to_numpy(), dtype="string", name=npi_col)


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(f"Column {column!r} not in DataFrame")
    return pd.to_numeric(df[column], errors="coerce").astype("float64")


def random_baseline(
    df: pd.DataFrame, seed: int = 0, npi_col: str = NPI_COL
) -> pd.Series:
    """Uniform [0, 1) random scores, reproducible for a given ``seed``.

    Scores are drawn in sorted-NPI order, so the score of an NPI depends only on
    the seed and the *set* of NPIs, not on the row order of ``df``. Use several
    seeds and report mean +/- spread; the expected precision@K of this baseline
    equals the positive base rate.
    """
    index = _npi_index(df, npi_col)
    order = np.argsort(index.to_numpy(dtype=object), kind="stable")
    draws = np.random.default_rng(seed).random(len(index))
    values = np.empty(len(index), dtype="float64")
    values[order] = draws
    return pd.Series(values, index=index, name=f"random_seed{seed}")


def total_payment_baseline(
    df: pd.DataFrame, column: str = PAYMENT_COL, npi_col: str = NPI_COL
) -> pd.Series:
    """Score = total Medicare payment (``Tot_Mdcr_Pymt_Amt`` by default).

    This is the "expensive = risky" baseline: a model that does not beat it is
    mostly ranking by volume. Non-numeric values become NaN.
    """
    index = _npi_index(df, npi_col)
    values = _numeric(df, column).to_numpy()
    return pd.Series(values, index=index, name=f"total_{column}")


def peer_zscore_baseline(
    df: pd.DataFrame,
    column: str = PAYMENT_COL,
    group_cols: str | Sequence[str] = (SPECIALTY_COL,),
    *,
    robust: bool = True,
    min_size: int = 30,
    fallback: str = "nan",
    log1p: bool = False,
    npi_col: str = NPI_COL,
) -> pd.Series:
    """Signed z-score of ``column`` within peer groups defined by ``group_cols``.

    Higher (more positive) = further *above* peers = riskier. Providers far
    *below* their peers get large negative scores, i.e. ranked as low risk.

    Parameters
    ----------
    column:
        Numeric column to compare (non-numeric values become NaN).
    group_cols:
        Peer-group key, e.g. ``"Rndrng_Prvdr_Type"`` (specialty) or
        ``["Rndrng_Prvdr_Type", "Rndrng_Prvdr_State_Abrvtn"]`` (specialty x state).
    robust:
        ``True`` (default): ``(x - median) / (1.4826 * MAD)``.
        ``False``: ``(x - mean) / std`` with ``ddof=1``.
        A zero scale (MAD == 0, common with small integer counts, or std == 0)
        gives NaN for every member of that group (no meaningful spread).
    min_size:
        Minimum number of providers with a *non-null* ``column`` value in the
        group. Smaller groups get the ``fallback`` treatment.
    fallback:
        ``"nan"`` (default): too-small groups score NaN.
        ``"global"``: too-small groups are scored against the whole population
        (all providers with a non-null group key and value).
        TODO: hierarchical back-off (specialty x state -> specialty -> global).
    log1p:
        Apply ``log1p`` to ``column`` first (recommended for heavy-tailed money
        and count columns). Negative values (< -1 after coercion) become NaN.

    Providers with a missing group key or missing value score NaN.

    Note: peer statistics are computed on whatever ``df`` is passed in. That is fine
    for a baseline (no labels are used), but the MVP model must fit medians/MADs on
    the train split only and apply them to test, so it cannot reuse this as is.
    """
    if fallback not in _FALLBACKS:
        raise ValueError(f"fallback must be one of {_FALLBACKS}, got {fallback!r}")
    if min_size < 2:
        raise ValueError("min_size must be >= 2 (a z-score needs a spread)")
    keys = [group_cols] if isinstance(group_cols, str) else list(group_cols)
    if not keys:
        raise ValueError("group_cols must name at least one column")
    missing = [k for k in keys if k not in df.columns]
    if missing:
        raise KeyError(f"Group columns not in DataFrame: {missing}")

    index = _npi_index(df, npi_col)
    x = _numeric(df, column).reset_index(drop=True)
    if log1p:
        x = x.where(x > -1)
        x = np.log1p(x)
    groups = df[keys].reset_index(drop=True)
    has_key = groups.notna().all(axis=1)
    x = x.where(has_key)

    grouped = x.groupby([groups[k] for k in keys], dropna=True)
    size = grouped.transform("count")
    if robust:
        center = grouped.transform("median")
        scale = (x - center).abs().groupby(
            [groups[k] for k in keys], dropna=True
        ).transform("median") * MAD_SCALE
    else:
        center = grouped.transform("mean")
        scale = grouped.transform("std")  # ddof=1

    z = _safe_z(x, center, scale)
    too_small = size < min_size
    z = z.where(~too_small)

    if fallback == "global":
        valid = x.dropna()
        if robust:
            g_center = valid.median()
            g_scale = (valid - g_center).abs().median() * MAD_SCALE
        else:
            g_center = valid.mean()
            g_scale = valid.std()
        g_z = _safe_z(x, g_center, g_scale)
        z = z.where(~too_small, g_z)

    name = f"peer_{'robust_' if robust else ''}z_{column}_by_{'x'.join(keys)}"
    return pd.Series(z.to_numpy(dtype="float64"), index=index, name=name)


def _safe_z(x: pd.Series, center, scale) -> pd.Series:
    """(x - center) / scale with NaN where scale is zero, NaN or non-finite."""
    scale = pd.Series(scale, index=x.index) if np.isscalar(scale) else scale
    ok = scale.notna() & np.isfinite(scale) & (scale > 0)
    return ((x - center) / scale.where(ok)).astype("float64")


def rank_unscored_last(scores: pd.Series) -> pd.Series:
    """Replace NaN/inf scores with a value strictly below every finite score.

    Unscored providers (small peer group, zero spread, missing value) stay in the
    evaluation population, so recall's denominator and the base rate are unchanged.
    They are ranked at the bottom instead of being dropped. metrics.py rejects NaN,
    so pass baseline output through this first.

    All unscored rows share one floor value, so they tie. Pass ``ties="pessimistic"``
    (or ``ids``) to the metric functions so labelled rows never benefit from the tie.
    """
    out = scores.astype("float64").copy()
    bad = ~np.isfinite(out.to_numpy())
    if not bad.any():
        return out
    finite = out[~bad]
    floor = (finite.min() - 1.0) if len(finite) else 0.0
    out[bad] = floor
    return out
