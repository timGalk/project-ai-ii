"""Ranking metrics at K for the Healthcare Fraud Risk Ranking project (E1).

All functions take a risk ``scores`` vector (higher = riskier) and a binary
``labels`` vector (1 = provider on the OIG LEIE exclusion list, our weak
positive label; 0 = not excluded). Definitions follow PLAN.pdf section 6:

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

KValue = int | float
"""A K value: int = absolute count, float in (0, 1] = fraction of the population."""

DEFAULT_KS: tuple[KValue, ...] = (100, 500, 1000, 0.01)
"""K values fixed before results (PLAN.pdf section 6): 100, 500, 1000, top 1%."""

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


def _validate_scores(scores: object) -> np.ndarray:
    arr = _object_to_numeric(_as_1d(scores, "scores"))
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"scores must be numeric, got dtype {arr.dtype}.")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        bad = int(np.sum(~np.isfinite(arr)))
        raise ValueError(f"scores contain {bad} NaN/inf value(s); impute or drop them first.")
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
    """Tidy table with one row per K (default K = 100, 500, 1000, 1%).

    Columns: k_label, k_requested, k_used, n, n_positives, base_rate, tp,
    precision, recall, lift, k_covers_all (True when the top K is the whole
    population, so recall/lift are trivially 1).
    """
    if len(ks) == 0:
        raise ValueError("ks must contain at least one K.")
    s, y, _, i = _validate(scores, labels, ids=ids)
    return _metrics_from_arrays(s, y, i, ks, ties)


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
    "TIE_MODES",
    "PeerGroupResult",
    "k_label",
    "lift_at_k",
    "peer_group_summary",
    "precision_at_k",
    "rank_order",
    "recall_at_k",
    "resolve_k",
    "summarize_at_k",
]
