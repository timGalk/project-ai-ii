"""Ranking metrics for the Healthcare Fraud Risk Ranking project (E1).

All functions take a risk ``scores`` vector (higher = riskier) and a binary
``labels`` vector (1 = provider on the OIG LEIE exclusion list, our weak
positive label; 0 = unlabelled). Definitions follow PLAN.md:

* Precision@K = positives in top K / K
* Recall@K    = positives in top K / all positives
* Lift@K      = Precision@K / base rate, where base rate = positives / n

Conventions (fixed here so every model is scored the same way):

K
    An ``int`` >= 1 is an absolute count (e.g. 100). A ``float`` in (0, 1]
    is a fraction of the population: ``k_used = ceil(fraction * n)`` with a
    floor of 1 (so "top 1%" of 150 providers is 2). Floats above 1 and bools
    are rejected to avoid guessing. If K > n, K is clipped to n and the
    metric is computed with ``k_used = min(K, n)`` (precision divides by
    ``k_used``, not the requested K). Summary tables report both.

Tie-breaking (deterministic)
    Rows are sorted by score descending with a *stable* sort, so rows with
    equal scores keep their original input order (lower position first).
    Caveat: if the input order correlates with the labels (e.g. labelled rows
    appended at the end), ties are not neutral. Use ``ties="pessimistic"``
    (positives placed last within a tie) and ``ties="optimistic"`` (positives
    first) to bound the effect of ties, or pass ``ids`` to break ties by an
    identifier such as NPI (ascending) instead of input position.

Degenerate rows
    ``k_covers_all`` is True when ``k_used == n`` (K requested >= population or
    group size). Such rows have recall 1.0 and lift 1.0 regardless of the
    model; exclude them before averaging across peer groups.

Zero positives
    Recall@K and Lift@K are undefined and return ``NaN`` (no exception).
    Precision@K stays well-defined and returns 0.0.

Inputs
    Arrays, lists or pandas Series. Inputs are used *positionally*; if two
    pandas Series with different indices are passed, a ``ValueError`` is
    raised instead of silently misaligning them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

KValue = int | float
"""A K value: int = absolute count, float in (0, 1] = fraction of the population."""

DEFAULT_KS: tuple[KValue, ...] = (0.01, 0.05)
"""Default fractional budgets fixed before evaluation: top 1% and 5%."""

HIT_COUNT_KS = (100, 500, 1000)
"""Absolute review budgets reported as counts."""

DEFAULT_MIN_GROUP_SIZE = 100
"""Default minimum peer-group size; smaller groups are skipped (open question)."""

TIE_MODES = ("stable", "pessimistic", "optimistic")

SUMMARY_COLUMNS = [
    "k_label",
    "k_requested",
    "k_used",
    "n",
    "n_positives",
    "base_rate",
    "tp",
    "precision",
    "recall",
    "lift",
    "k_covers_all",
]


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _check_index_alignment(named: dict[str, object]) -> None:
    series = {name: obj for name, obj in named.items() if isinstance(obj, pd.Series)}
    if len(series) < 2:
        return
    items = list(series.items())
    first_name, first = items[0]
    for name, other in items[1:]:
        if not first.index.equals(other.index):
            raise ValueError(
                f"pandas Series '{first_name}' and '{name}' have different indices; "
                "align them first (inputs are used positionally)."
            )


def _as_1d(values: object, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}.")
    return arr


def _object_to_numeric(arr: np.ndarray) -> np.ndarray:
    """Convert an object array holding only real numbers (e.g. after a merge) to float.

    Anything else (strings, None, mixed) is returned unchanged and rejected later.
    """
    if arr.dtype != object:
        return arr
    if all(isinstance(v, (Real, np.number)) and not isinstance(v, (bool, np.bool_)) for v in arr):
        return arr.astype(np.float64)
    return arr


def _validate_scores(scores: object, name: str = "scores") -> np.ndarray:
    arr = _object_to_numeric(_as_1d(scores, name))
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}.")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"{name} contain {bad} NaN/inf value(s); impute or drop them first.")
    return arr


def _validate_labels(labels: object) -> np.ndarray:
    arr = _object_to_numeric(_as_1d(labels, "labels"))
    if arr.dtype == bool:
        return arr.astype(np.int64)
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"labels must be binary 0/1 or bool, got dtype {arr.dtype}.")
    if np.issubdtype(arr.dtype, np.floating) and np.any(np.isnan(arr)):
        raise ValueError("labels contain NaN; labels must be binary 0/1.")
    uniq = np.unique(arr)
    if not np.all(np.isin(uniq, [0, 1])):
        raise ValueError(
            f"labels must be binary 0/1, found values {uniq[~np.isin(uniq, [0, 1])][:5].tolist()}."
        )
    return arr.astype(np.int64)


def _validate(
    scores: object,
    labels: object,
    *,
    groups: object | None = None,
    ids: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    named = {"scores": scores, "labels": labels}
    if groups is not None:
        named["groups"] = groups
    if ids is not None:
        named["ids"] = ids
    _check_index_alignment(named)

    s = _validate_scores(scores)
    y = _validate_labels(labels)
    if len(s) == 0:
        raise ValueError("scores and labels are empty.")
    if len(s) != len(y):
        raise ValueError(f"length mismatch: scores has {len(s)} rows, labels has {len(y)}.")

    g = None
    if groups is not None:
        g = _as_1d(groups, "groups")
        if len(g) != len(s):
            raise ValueError(f"length mismatch: scores has {len(s)} rows, groups has {len(g)}.")
        if pd.isna(g).any():
            raise ValueError(
                "groups contain missing values; fill them explicitly (e.g. 'UNKNOWN') first."
            )

    i = None
    if ids is not None:
        i = _as_1d(ids, "ids")
        if len(i) != len(s):
            raise ValueError(f"length mismatch: scores has {len(s)} rows, ids has {len(i)}.")
        if pd.isna(i).any():
            raise ValueError("ids contain missing values.")
    return s, y, g, i


# --------------------------------------------------------------------------- #
# K handling and ranking
# --------------------------------------------------------------------------- #
def resolve_k(k: KValue, n: int) -> int:
    """Turn a requested K into the number of rows actually taken (``k_used``).

    * int >= 1 -> ``min(k, n)``
    * float in (0, 1] -> ``max(1, ceil(k * n))`` (rounded to 9 decimals before
      the ceiling so that e.g. 0.07 * 100 gives 7, not 8)
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}.")
    if isinstance(k, bool):
        raise TypeError("k must be an int count or a float fraction, not bool.")
    if isinstance(k, Integral):
        if k < 1:
            raise ValueError(f"integer k must be >= 1, got {k}.")
        return int(min(int(k), n))
    if isinstance(k, Real):
        k = float(k)
        if not math.isfinite(k) or k <= 0 or k > 1:
            raise ValueError(
                f"float k is a fraction and must be in (0, 1], got {k}; "
                "pass an int for an absolute count."
            )
        return int(min(n, max(1, math.ceil(round(k * n, 9)))))
    raise TypeError(f"k must be an int or float, got {type(k).__name__}.")


def k_label(k: KValue) -> str:
    """Human-readable label: ``100`` -> "100", ``0.01`` -> "1%"."""
    if isinstance(k, Integral) and not isinstance(k, bool):
        return str(int(k))
    return f"{float(k) * 100:g}%"


def _ranking(
    s: np.ndarray, y: np.ndarray, ids: np.ndarray | None, ties: str
) -> np.ndarray:
    if ties not in TIE_MODES:
        raise ValueError(f"ties must be one of {TIE_MODES}, got {ties!r}.")
    position = np.arange(len(s))
    keys: list[np.ndarray] = [position]  # last-resort key: input position
    if ids is not None:
        keys.insert(0, np.unique(ids, return_inverse=True)[1].ravel())
    if ties == "pessimistic":
        keys.insert(0, y)  # 0 before 1 -> positives last within a tie
    elif ties == "optimistic":
        keys.insert(0, -y)  # positives first within a tie
    keys.insert(0, -s)
    # np.lexsort uses the LAST key as primary, so reverse our priority list.
    return np.lexsort(tuple(reversed(keys)))


def rank_order(
    scores: object,
    labels: object | None = None,
    *,
    ids: object | None = None,
    ties: str = "stable",
) -> np.ndarray:
    """Row positions sorted from highest to lowest risk using the module's tie rule.

    ``labels`` is only needed for ``ties="pessimistic"`` / ``"optimistic"``.
    """
    if labels is None:
        if ties != "stable":
            raise ValueError("labels are required for pessimistic/optimistic tie-breaking.")
        labels = np.zeros(len(np.asarray(scores)), dtype=np.int64)
    s, y, _, i = _validate(scores, labels, ids=ids)
    return _ranking(s, y, i, ties)


def _tp_at_k(order: np.ndarray, y: np.ndarray, k_used: int) -> int:
    return int(y[order[:k_used]].sum())


def _metrics_from_arrays(
    s: np.ndarray, y: np.ndarray, ids: np.ndarray | None, ks: Sequence[KValue], ties: str
) -> pd.DataFrame:
    n = len(s)
    n_pos = int(y.sum())
    base_rate = n_pos / n
    order = _ranking(s, y, ids, ties)
    rows = []
    for k in ks:
        k_used = resolve_k(k, n)
        tp = _tp_at_k(order, y, k_used)
        precision = tp / k_used
        if n_pos == 0:
            recall = float("nan")
            lift = float("nan")
        else:
            recall = tp / n_pos
            lift = precision / base_rate
        rows.append(
            {
                "k_label": k_label(k),
                "k_requested": k,
                "k_used": k_used,
                "n": n,
                "n_positives": n_pos,
                "base_rate": base_rate,
                "tp": tp,
                "precision": precision,
                "recall": recall,
                "lift": lift,
                "k_covers_all": k_used >= n,
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


# --------------------------------------------------------------------------- #
# Public metric functions
# --------------------------------------------------------------------------- #
def precision_at_k(
    scores: object,
    labels: object,
    k: KValue,
    *,
    ids: object | None = None,
    ties: str = "stable",
) -> float:
    """Positives in the top ``k_used`` rows divided by ``k_used`` (0.0 if no positives)."""
    s, y, _, i = _validate(scores, labels, ids=ids)
    return float(_metrics_from_arrays(s, y, i, [k], ties)["precision"].iloc[0])


def recall_at_k(
    scores: object,
    labels: object,
    k: KValue,
    *,
    ids: object | None = None,
    ties: str = "stable",
) -> float:
    """Positives in the top ``k_used`` rows divided by all positives (NaN if none)."""
    s, y, _, i = _validate(scores, labels, ids=ids)
    return float(_metrics_from_arrays(s, y, i, [k], ties)["recall"].iloc[0])


def lift_at_k(
    scores: object,
    labels: object,
    k: KValue,
    *,
    ids: object | None = None,
    ties: str = "stable",
) -> float:
    """Precision@K divided by the base rate (positives / n); NaN if no positives."""
    s, y, _, i = _validate(scores, labels, ids=ids)
    return float(_metrics_from_arrays(s, y, i, [k], ties)["lift"].iloc[0])


def summarize_at_k(
    scores: object,
    labels: object,
    ks: Sequence[KValue] = DEFAULT_KS,
    *,
    ids: object | None = None,
    ties: str = "stable",
) -> pd.DataFrame:
    """Tidy table with one row per K (defaults to the top 1% and 5%).

    Columns: k_label, k_requested, k_used, n, n_positives, base_rate, tp,
    precision, recall, lift, k_covers_all (True when the top K is the whole
    population, so recall/lift are trivially 1).
    """
    if len(ks) == 0:
        raise ValueError("ks must contain at least one K.")
    s, y, _, i = _validate(scores, labels, ids=ids)
    return _metrics_from_arrays(s, y, i, ks, ties)


def hit_counts_at_k(
    scores: object, labels: object, *, ids: object | None = None, ties: str = "stable"
) -> pd.DataFrame:
    """Report raw hits for the fixed 100, 500 and 1,000-provider budgets."""
    summary = summarize_at_k(scores, labels, HIT_COUNT_KS, ids=ids, ties=ties)
    return summary[["k_requested", "k_used", "tp"]]


def _twice_unlabelled_rank(scores: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """For each positive, count twice the unlabelled scores below it plus ties."""
    unlabelled = np.sort(scores[~positive])
    labelled_scores = scores[positive]
    return (
        np.searchsorted(unlabelled, labelled_scores, side="left")
        + np.searchsorted(unlabelled, labelled_scores, side="right")
    )


def positive_percentiles(scores: object, labels: object) -> np.ndarray:
    """Fraction of unlabelled providers each positive outranks, with half credit for ties.

    Values are in [0, 1] and follow the positives' input order. Returns an
    empty array without positives and NaNs without unlabelled providers.
    """
    s, y, _, _ = _validate(scores, labels)
    positive = y == 1
    n_unlabelled = int((~positive).sum())
    if not n_unlabelled:
        return np.full(len(y), np.nan)
    return _twice_unlabelled_rank(s, positive) / (2 * n_unlabelled)


def roc_auc(scores: object, labels: object) -> float:
    """Rank-based ROC AUC with average ranks for ties, or NaN for a single class."""
    percentiles = positive_percentiles(scores, labels)
    return float(percentiles.mean()) if percentiles.size else float("nan")


def recall_curve(
    scores: object,
    labels: object,
    *,
    payments: object | None = None,
    ids: object | None = None,
    ties: str = "stable",
) -> pd.DataFrame:
    """Recall at every ranked prefix, including the empty prefix.

    Returns the number of providers reviewed, their share of the cohort, and
    recall. When payments are supplied, also returns the prefix's share of
    total payments. Undefined shares or recall are NaN.
    """
    _check_index_alignment(
        {"scores": scores, "labels": labels, "payments": payments, "ids": ids}
    )
    s, y, _, i = _validate(scores, labels, ids=ids)
    order = _ranking(s, y, i, ties)
    k = np.arange(len(y) + 1)
    hits = np.r_[0, np.cumsum(y[order])]
    n_positives = hits[-1]
    result = pd.DataFrame({
        "k_used": k,
        "provider_share": k / len(y),
        "recall": hits / n_positives if n_positives else np.nan,
    })
    if payments is not None:
        values = _validate_scores(payments, "payments")
        if len(values) != len(y):
            raise ValueError("length mismatch: payments must have one value per provider.")
        if (values < 0).any():
            raise ValueError("payments must be non-negative.")
        cumulative = np.r_[0, np.cumsum(values[order])]
        total = cumulative[-1]
        if not np.isfinite(total):
            raise ValueError("total payments must be finite.")
        result["payment_share"] = cumulative / total if total else np.nan
    return result


def _validate_pair(
    scores_a: object, scores_b: object, labels: object, ids: object | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    _check_index_alignment({"scores_a": scores_a, "scores_b": scores_b, "labels": labels, "ids": ids})
    a, y, _, i = _validate(scores_a, labels, ids=ids)
    b = _validate_scores(scores_b, "scores_b")
    if len(a) != len(b):
        raise ValueError(f"length mismatch: scores_a has {len(a)} rows, scores_b has {len(b)}.")
    return a, b, y, i


class WilcoxonResult(NamedTuple):
    """Two-sided Wilcoxon signed-rank statistic and p-value."""

    statistic: float
    pvalue: float


def wilcoxon_paired(scores_a: object, scores_b: object, labels: object) -> WilcoxonResult:
    """Compare the percentile ranks of the same positives across two rankings."""
    a, b, y, _ = _validate_pair(scores_a, scores_b, labels)
    positive = y == 1
    if not positive.any() or positive.all():
        return WilcoxonResult(np.nan, np.nan)
    # A common denominator cancels in the signed ranks. Integer differences
    # preserve ties that subtraction of the fractions could lose to rounding.
    differences = _twice_unlabelled_rank(a, positive) - _twice_unlabelled_rank(b, positive)
    if not differences.any():
        return WilcoxonResult(0.0, 1.0)
    result = wilcoxon(differences)
    return WilcoxonResult(float(result.statistic), float(result.pvalue))


def _bootstrap_ranking(
    scores: np.ndarray, y: np.ndarray, ids: np.ndarray | None, ties: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the positive order and each unlabelled row's three position bounds.

    The bounds count positives ahead in the ranking, and positives with
    strictly greater and greater-or-equal scores. Only the first bound uses
    deterministic tie-breaking. The other two give AUC's half credit.
    """
    order = _ranking(scores, y, ids, ties)
    positive = y == 1
    ranked_positive = positive[order]
    ranked_positions = np.empty_like(order)
    ranked_positions[order] = np.arange(len(order))
    positive_order = np.searchsorted(np.flatnonzero(positive), order[ranked_positive])
    negative_positions = ranked_positions[~positive]
    positions_ahead = np.searchsorted(np.flatnonzero(ranked_positive), negative_positions)
    descending_score_keys = -scores[order[ranked_positive]]
    negative_score_keys = -scores[~positive]
    bins = np.column_stack((
        positions_ahead,
        np.searchsorted(descending_score_keys, negative_score_keys, side="left"),
        np.searchsorted(descending_score_keys, negative_score_keys, side="right"),
    ))
    return positive_order, bins


def _bootstrap_metrics(
    positive_counts: np.ndarray,
    negative_counts: np.ndarray,
    positive_order: np.ndarray,
    bins: np.ndarray,
    k: int,
) -> tuple[float, float]:
    ordered_positives = positive_counts[positive_order]
    positive_prefix = np.r_[0, np.cumsum(ordered_positives)]
    n_positive = positive_prefix[-1]
    negative_prefix = np.bincount(
        bins[:, 0], weights=negative_counts, minlength=len(positive_prefix),
    ).cumsum()
    before_positive = negative_prefix[:-1] + positive_prefix[:-1]
    hits = np.clip(k - before_positive, 0, ordered_positives).sum()
    winning_pairs_twice = np.dot(
        negative_counts, positive_prefix[bins[:, 1]] + positive_prefix[bins[:, 2]],
    )
    return (
        winning_pairs_twice / (2 * int(n_positive) * int(negative_counts.sum())),
        hits / n_positive,
    )


def paired_bootstrap(
    scores_a: object,
    scores_b: object,
    labels: object,
    n: int = 10_000,
    seed: int = 0,
    *,
    ids: object | None = None,
    ties: str = "stable",
) -> pd.DataFrame:
    """Point estimates and 95% percentile intervals for AUC and Recall@1%.

    Returns rows for ranking A, ranking B, and the paired difference A minus B.
    Each replicate resamples positives and unlabelled providers separately,
    holds the model scores fixed, and shares the provider draw between rankings.
    Bootstrap copies of a row keep that row's original tie position.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive number of bootstrap replicates.")
    a, b, y, i = _validate_pair(scores_a, scores_b, labels, ids)
    k = resolve_k(0.01, len(y))
    n_positive = int(y.sum())
    n_unlabelled = len(y) - n_positive
    if n_positive and n_unlabelled:
        order_a, bins_a = _bootstrap_ranking(a, y, i, ties)
        order_b, bins_b = _bootstrap_ranking(b, y, i, ties)
        # Unlabelled rows in the same joint bin affect both metrics identically.
        # Drawing counts for the joint bins preserves the pairing while making
        # each replicate depend on the number of bins, not the cohort size.
        joint_bins, counts = np.unique(
            np.column_stack((bins_a, bins_b)), axis=0, return_counts=True,
        )
        bins_a, bins_b = joint_bins[:, :3], joint_bins[:, 3:]
        estimate_a = _bootstrap_metrics(np.ones(n_positive, dtype=int), counts, order_a, bins_a, k)
        estimate_b = _bootstrap_metrics(np.ones(n_positive, dtype=int), counts, order_b, bins_b, k)

        rng = np.random.default_rng(seed)
        positive_probs = np.full(n_positive, 1 / n_positive)
        negative_probs = counts / n_unlabelled
        draws = np.empty((n, 2, 2))
        for replicate in range(n):
            pos_draw = rng.multinomial(n_positive, positive_probs)
            neg_draw = rng.multinomial(n_unlabelled, negative_probs)
            draws[replicate, 0] = _bootstrap_metrics(pos_draw, neg_draw, order_a, bins_a, k)
            draws[replicate, 1] = _bootstrap_metrics(pos_draw, neg_draw, order_b, bins_b, k)
    else:
        recall = recall_at_k(a, y, 0.01, ids=i, ties=ties)
        estimate_a = estimate_b = (np.nan, recall)
        draws = np.broadcast_to(estimate_a, (1, 2, 2))

    estimates = np.asarray([estimate_a, estimate_b])
    estimates = np.vstack((estimates, estimates[0] - estimates[1]))
    samples = np.concatenate((draws, (draws[:, 0] - draws[:, 1])[:, None, :]), axis=1)
    lower, upper = np.quantile(samples, (0.025, 0.975), axis=0)
    return pd.DataFrame({
        "metric": ["roc_auc", "recall_at_1pct"] * 3,
        "comparison": np.repeat(["a", "b", "a_minus_b"], 2),
        "estimate": estimates.ravel(),
        "ci_low": lower.ravel(),
        "ci_high": upper.ravel(),
    })


class PeerGroupResult(NamedTuple):
    """Output of :func:`peer_group_summary`.

    metrics: one row per (evaluated group, K), with a leading ``group`` column.
    skipped: one row per skipped group: group, n, n_positives, reason.
    """

    metrics: pd.DataFrame
    skipped: pd.DataFrame


def peer_group_summary(
    scores: object,
    labels: object,
    groups: object,
    ks: Sequence[KValue] = DEFAULT_KS,
    *,
    min_size: int = DEFAULT_MIN_GROUP_SIZE,
    min_positives: int = 1,
    ids: object | None = None,
    ties: str = "stable",
) -> PeerGroupResult:
    """Metrics at K computed separately inside each peer group (e.g. specialty, state).

    Each group is ranked on its own rows only (same global scores, so the
    within-group order equals the global order restricted to the group).
    Base rate and lift use the *group's own* base rate, not the global one.
    Groups are processed in sorted key order (deterministic output).

    A group is skipped (and listed in ``skipped``) when it has fewer than
    ``min_size`` rows (reason ``"too_small"``) or fewer than ``min_positives``
    positives (reason ``"no_positives"`` when 0, else ``"too_few_positives"``).
    Integer K larger than a group is clipped to the group size; see
    ``k_used``. For multi-column groups (e.g. specialty x state) pass a
    combined key such as ``df["specialty"] + "|" + df["state"]``.
    """
    if isinstance(min_size, bool) or not isinstance(min_size, Integral) or min_size < 1:
        raise ValueError(f"min_size must be a positive integer, got {min_size!r}.")
    if isinstance(min_positives, bool) or not isinstance(min_positives, Integral) or min_positives < 1:
        raise ValueError(f"min_positives must be a positive integer, got {min_positives!r}.")
    if len(ks) == 0:
        raise ValueError("ks must contain at least one K.")
    s, y, g, i = _validate(scores, labels, groups=groups, ids=ids)
    assert g is not None

    codes, uniques = pd.factorize(g, sort=True)
    metric_frames = []
    skipped_rows = []
    for code, group in enumerate(uniques):
        mask = codes == code
        n = int(mask.sum())
        n_pos = int(y[mask].sum())
        reason = None
        if n < min_size:
            reason = "too_small"
        elif n_pos == 0:
            reason = "no_positives"
        elif n_pos < min_positives:
            reason = "too_few_positives"
        if reason is not None:
            skipped_rows.append({"group": group, "n": n, "n_positives": n_pos, "reason": reason})
            continue
        frame = _metrics_from_arrays(s[mask], y[mask], None if i is None else i[mask], ks, ties)
        frame.insert(0, "group", group)
        metric_frames.append(frame)

    if metric_frames:
        metrics = pd.concat(metric_frames, ignore_index=True)
    else:
        metrics = pd.DataFrame(columns=["group", *SUMMARY_COLUMNS])
    skipped = pd.DataFrame(skipped_rows, columns=["group", "n", "n_positives", "reason"])
    return PeerGroupResult(metrics=metrics, skipped=skipped)


__all__ = [
    "DEFAULT_KS",
    "DEFAULT_MIN_GROUP_SIZE",
    "HIT_COUNT_KS",
    "TIE_MODES",
    "PeerGroupResult",
    "WilcoxonResult",
    "hit_counts_at_k",
    "k_label",
    "lift_at_k",
    "paired_bootstrap",
    "peer_group_summary",
    "positive_percentiles",
    "precision_at_k",
    "rank_order",
    "recall_at_k",
    "recall_curve",
    "resolve_k",
    "roc_auc",
    "summarize_at_k",
    "wilcoxon_paired",
]
