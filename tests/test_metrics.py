"""Tests for src.eval.metrics (E1). All expected values are hand-computed."""

import math

import numpy as np
import pandas as pd
import pytest

from src.eval.metrics import (
    DEFAULT_KS,
    hit_counts_at_k,
    k_label,
    lift_at_k,
    paired_bootstrap,
    peer_group_summary,
    positive_percentiles,
    precision_at_k,
    rank_order,
    recall_at_k,
    recall_curve,
    resolve_k,
    roc_auc,
    summarize_at_k,
    wilcoxon_paired,
)

# n = 10, positives at positions 0, 2, 5 -> n_pos = 3, base rate = 0.3.
SCORES = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
LABELS = [1, 0, 1, 0, 0, 1, 0, 0, 0, 0]


def test_auc_is_mean_positive_percentile_with_half_credit_for_ties():
    scores = [2, 3, 1, 2, 3]
    labels = [1, 0, 0, 0, 1]
    assert positive_percentiles(scores, labels) == pytest.approx([0.5, 5 / 6])
    assert roc_auc(scores, labels) == pytest.approx(2 / 3)
    assert roc_auc(scores[::-1], labels[::-1]) == pytest.approx(2 / 3)
    assert roc_auc([2, 1], [1, 0]) == 1
    assert roc_auc([1, 2], [1, 0]) == 0


@pytest.mark.parametrize("labels", [[0, 0], [1, 1]])
def test_auc_and_wilcoxon_are_undefined_for_one_class(labels):
    assert math.isnan(roc_auc([1, 2], labels))
    assert math.isnan(wilcoxon_paired([1, 2], [2, 1], labels).pvalue)


def test_recall_curve_uses_ranked_prefix_for_provider_and_payment_budgets():
    scores, labels, payments, ids = [2, 1, 2], [1, 1, 0], [10, 0, 30], [20, 10, 5]
    curve = recall_curve(scores, labels, payments=payments, ids=ids)
    assert curve["provider_share"].tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert curve["payment_share"].tolist() == pytest.approx([0, 0.75, 1, 1])
    assert curve["recall"].tolist() == [0, 0, 0.5, 1]
    assert curve["recall"].iloc[2] == recall_at_k(scores, labels, 2, ids=ids)
    assert recall_curve([2, 1], [0, 0])["recall"].isna().all()
    assert recall_curve([2, 1], [0, 1], payments=[0, 0])["payment_share"].isna().all()
    with pytest.raises(ValueError, match="non-negative"):
        recall_curve(scores, labels, payments=[-1, 1, 1])


def test_absolute_budgets_produce_only_hit_counts():
    hits = hit_counts_at_k([3, 2, 1], [0, 1, 1])
    assert hits.to_dict("list") == {
        "k_requested": [100, 500, 1000], "k_used": [3, 3, 3], "tp": [2, 2, 2],
    }


def test_wilcoxon_pairs_the_same_providers_and_handles_identical_percentiles():
    labels = [1, 0, 1, 0]
    scores_a = [3, 2, 1, 0]
    assert wilcoxon_paired(scores_a, scores_a, labels) == (0, 1)
    # Both rankings have the same distribution of positive percentiles.
    # The providers swap percentiles, so the signed ranks are non-zero.
    assert wilcoxon_paired(scores_a, [1, 2, 3, 0], labels) == (1.5, 1)


def test_paired_metrics_reject_misaligned_series():
    scores_a = pd.Series([2, 1], index=["provider-a", "provider-b"])
    scores_b = scores_a.iloc[::-1]
    for metric in (wilcoxon_paired, paired_bootstrap):
        with pytest.raises(ValueError, match="different indices"):
            metric(scores_a, scores_b, [0, 1])


def test_paired_bootstrap_reports_point_estimates_and_reproducible_intervals():
    a, b, labels = [2, 2, 3, 0], [0, 1, 1, 2], [0, 1, 1, 0]
    result = paired_bootstrap(a, b, labels, n=500, seed=10).set_index(["metric", "comparison"])
    assert result.loc[("roc_auc", "a"), "estimate"] == roc_auc(a, labels)
    assert result.loc[("roc_auc", "b"), "estimate"] == roc_auc(b, labels)
    difference = result.loc[("recall_at_1pct", "a_minus_b")]
    assert difference["estimate"] == recall_at_k(a, labels, 0.01) - recall_at_k(b, labels, 0.01)
    assert difference["ci_low"] == -0.5
    assert difference["ci_high"] == 0.5
    pd.testing.assert_frame_equal(
        result, paired_bootstrap(a, b, labels, n=500, seed=10).set_index(["metric", "comparison"]),
    )
    identical = paired_bootstrap(a, a, labels, n=20).query('comparison == "a_minus_b"')
    assert (identical[["estimate", "ci_low", "ci_high"]] == 0).all().all()


@pytest.mark.parametrize("labels", [[0, 0], [1, 1]])
def test_paired_bootstrap_keeps_defined_recall_if_auc_is_undefined(labels):
    result = paired_bootstrap([1, 2], [2, 1], labels, n=10).set_index(["metric", "comparison"])
    assert result.loc["roc_auc"].isna().all().all()
    expected_recall = recall_at_k([1, 2], labels, 0.01)
    assert result.loc[("recall_at_1pct", "a")].tolist() == pytest.approx(
        [expected_recall] * 3, nan_ok=True,
    )


# --------------------------------------------------------------------------- #
# Hand-computed toy example
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("k", "precision", "recall", "lift"),
    [
        (1, 1.0, 1 / 3, 1.0 / 0.3),
        (3, 2 / 3, 2 / 3, (2 / 3) / 0.3),
        (5, 2 / 5, 2 / 3, 0.4 / 0.3),
        (6, 3 / 6, 1.0, 0.5 / 0.3),
        (0.2, 1 / 2, 1 / 3, 0.5 / 0.3),  # 20% of 10 -> K = 2
    ],
)
def test_toy_example(k, precision, recall, lift):
    assert precision_at_k(SCORES, LABELS, k) == pytest.approx(precision)
    assert recall_at_k(SCORES, LABELS, k) == pytest.approx(recall)
    assert lift_at_k(SCORES, LABELS, k) == pytest.approx(lift)


def test_order_of_rows_does_not_matter_when_scores_distinct():
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(SCORES))
    s = np.asarray(SCORES)[perm]
    y = np.asarray(LABELS)[perm]
    for k in (1, 3, 5, 0.2):
        assert precision_at_k(s, y, k) == pytest.approx(precision_at_k(SCORES, LABELS, k))
        assert recall_at_k(s, y, k) == pytest.approx(recall_at_k(SCORES, LABELS, k))


def test_perfect_ranking_and_full_population():
    # Recall@n = 1 and Lift@n = 1 for any ranking.
    assert recall_at_k(SCORES, LABELS, 10) == 1.0
    assert lift_at_k(SCORES, LABELS, 10) == pytest.approx(1.0)
    assert precision_at_k(SCORES, LABELS, 1.0) == pytest.approx(0.3)


def test_accepts_bool_labels_float_labels_and_series():
    s = pd.Series(SCORES)
    assert precision_at_k(s, pd.Series(LABELS).astype(bool), 3) == pytest.approx(2 / 3)
    assert precision_at_k(SCORES, [float(v) for v in LABELS], 3) == pytest.approx(2 / 3)
    assert precision_at_k([9, 8, 7], np.array([1, 0, 0], dtype=np.uint8), 1) == 1.0


def test_integer_scores_are_not_wrapped():
    # uint scores would wrap on negation if not cast to float first.
    s = np.array([1, 5, 3], dtype=np.uint8)
    assert precision_at_k(s, [0, 1, 0], 1) == 1.0


# --------------------------------------------------------------------------- #
# K handling
# --------------------------------------------------------------------------- #
def test_resolve_k_counts_and_fractions():
    assert resolve_k(100, 1000) == 100
    assert resolve_k(np.int64(5), 10) == 5
    assert resolve_k(0.01, 1000) == 10
    assert resolve_k(0.01, 150) == 2  # ceil(1.5)
    assert resolve_k(0.07, 100) == 7  # 0.07 * 100 = 7.000000000000001 in floats
    assert resolve_k(0.01, 50) == 1  # ceil(0.5) = 1
    assert resolve_k(0.001, 10) == 1  # floor of one row
    assert resolve_k(1.0, 10) == 10


def test_k_larger_than_n_is_clipped():
    assert resolve_k(1000, 10) == 10
    assert precision_at_k(SCORES, LABELS, 1000) == pytest.approx(0.3)  # 3 / k_used = 3 / 10
    assert recall_at_k(SCORES, LABELS, 1000) == 1.0
    assert lift_at_k(SCORES, LABELS, 1000) == pytest.approx(1.0)
    row = summarize_at_k(SCORES, LABELS, [1000]).iloc[0]
    assert row["k_requested"] == 1000
    assert row["k_used"] == 10
    assert bool(row["k_covers_all"]) is True


@pytest.mark.parametrize("bad_k", [0, -1, 1.5, 0.0, -0.1, float("nan"), True])
def test_invalid_k_raises(bad_k):
    with pytest.raises((ValueError, TypeError)):
        resolve_k(bad_k, 10)


def test_invalid_k_type_raises():
    with pytest.raises(TypeError, match="int or float"):
        resolve_k("100", 10)


def test_k_label():
    assert k_label(100) == "100"
    assert k_label(0.01) == "1%"
    assert k_label(0.005) == "0.5%"


# --------------------------------------------------------------------------- #
# Ties
# --------------------------------------------------------------------------- #
TIE_SCORES = [0.5, 0.5, 0.5, 0.1]
TIE_LABELS = [0, 1, 0, 1]


def test_ties_stable_uses_input_position():
    # Tie block (positions 0, 1, 2) kept in input order -> ranking 0, 1, 2, 3.
    assert rank_order(TIE_SCORES).tolist() == [0, 1, 2, 3]
    assert precision_at_k(TIE_SCORES, TIE_LABELS, 1) == 0.0  # position 0 is negative
    assert precision_at_k(TIE_SCORES, TIE_LABELS, 2) == 0.5  # positions 0, 1


def test_ties_are_deterministic_across_calls():
    results = {precision_at_k(TIE_SCORES, TIE_LABELS, 2) for _ in range(20)}
    assert results == {0.5}


def test_ties_pessimistic_and_optimistic_bound_the_stable_result():
    assert rank_order(TIE_SCORES, TIE_LABELS, ties="pessimistic").tolist() == [0, 2, 1, 3]
    assert rank_order(TIE_SCORES, TIE_LABELS, ties="optimistic").tolist() == [1, 0, 2, 3]
    assert precision_at_k(TIE_SCORES, TIE_LABELS, 2, ties="pessimistic") == 0.0
    assert precision_at_k(TIE_SCORES, TIE_LABELS, 2, ties="optimistic") == 0.5
    assert precision_at_k(TIE_SCORES, TIE_LABELS, 1, ties="optimistic") == 1.0
    # Outside the tie block the mode does not matter.
    for ties in ("stable", "pessimistic", "optimistic"):
        assert recall_at_k(TIE_SCORES, TIE_LABELS, 4, ties=ties) == 1.0


def test_ties_broken_by_ids():
    ids = [30, 10, 20, 40]  # within the tie: position 1 (id 10), 2 (id 20), 0 (id 30)
    assert rank_order(TIE_SCORES, ids=ids).tolist() == [1, 2, 0, 3]
    assert precision_at_k(TIE_SCORES, TIE_LABELS, 1, ids=ids) == 1.0
    # String ids (NPIs as text) work too.
    str_ids = ["c", "a", "b", "d"]
    assert rank_order(TIE_SCORES, ids=str_ids).tolist() == [1, 2, 0, 3]


def test_invalid_tie_mode_raises():
    with pytest.raises(ValueError, match="ties must be one of"):
        precision_at_k(TIE_SCORES, TIE_LABELS, 1, ties="random")
    with pytest.raises(ValueError, match="labels are required"):
        rank_order(TIE_SCORES, ties="pessimistic")


# --------------------------------------------------------------------------- #
# Zero positives
# --------------------------------------------------------------------------- #
def test_zero_positives_gives_nan_not_crash():
    labels = [0] * 10
    assert math.isnan(recall_at_k(SCORES, labels, 3))
    assert math.isnan(lift_at_k(SCORES, labels, 3))
    assert precision_at_k(SCORES, labels, 3) == 0.0
    table = summarize_at_k(SCORES, labels, [3, 0.5])
    assert table["recall"].isna().all()
    assert table["lift"].isna().all()
    assert (table["base_rate"] == 0.0).all()


# --------------------------------------------------------------------------- #
# Summary table
# --------------------------------------------------------------------------- #
def test_default_ks_are_fixed():
    assert DEFAULT_KS == (0.01, 0.05)


def test_summary_default_ks():
    rng = np.random.default_rng(42)
    n = 2000
    scores = rng.random(n)
    labels = (rng.random(n) < 0.05).astype(int)
    table = summarize_at_k(scores, labels)
    assert table["k_label"].tolist() == ["1%", "5%"]
    assert table["k_used"].tolist() == [20, 100]
    assert list(table.columns) == [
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
    assert not table["k_covers_all"].any()
    for _, row in table.iterrows():
        k = float(row["k_requested"])
        assert row["precision"] == pytest.approx(precision_at_k(scores, labels, k))
        assert row["recall"] == pytest.approx(recall_at_k(scores, labels, k))
        assert row["lift"] == pytest.approx(lift_at_k(scores, labels, k))
        assert row["tp"] == round(row["precision"] * row["k_used"])


def test_summary_toy_values():
    table = summarize_at_k(SCORES, LABELS, [3, 0.2]).set_index("k_label")
    assert table.loc["3", "tp"] == 2
    assert table.loc["3", "n_positives"] == 3
    assert table.loc["3", "base_rate"] == pytest.approx(0.3)
    assert table.loc["20%", "k_used"] == 2
    assert table.loc["20%", "recall"] == pytest.approx(1 / 3)


def test_summary_requires_ks():
    with pytest.raises(ValueError, match="at least one K"):
        summarize_at_k(SCORES, LABELS, [])


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        precision_at_k([0.1, 0.2], [1], 1)


def test_nan_and_inf_scores_raise():
    with pytest.raises(ValueError, match="NaN/inf"):
        precision_at_k([0.1, float("nan")], [1, 0], 1)
    with pytest.raises(ValueError, match="NaN/inf"):
        precision_at_k([0.1, float("inf")], [1, 0], 1)


@pytest.mark.parametrize("bad_labels", [[0, 2], [0, -1], [0.5, 1], ["a", "b"]])
def test_non_binary_labels_raise(bad_labels):
    with pytest.raises(ValueError, match="binary"):
        precision_at_k([0.1, 0.2], bad_labels, 1)


def test_nan_labels_raise():
    with pytest.raises(ValueError, match="NaN"):
        precision_at_k([0.1, 0.2], [1.0, float("nan")], 1)


def test_non_numeric_or_bool_scores_raise():
    with pytest.raises(ValueError, match="numeric"):
        precision_at_k(["a", "b"], [1, 0], 1)
    with pytest.raises(ValueError, match="numeric"):
        precision_at_k([True, False], [1, 0], 1)


def test_empty_and_2d_inputs_raise():
    with pytest.raises(ValueError, match="empty"):
        precision_at_k([], [], 1)
    with pytest.raises(ValueError, match="1-dimensional"):
        precision_at_k([[0.1, 0.2]], [[1, 0]], 1)


def test_misaligned_series_raise():
    s = pd.Series([0.9, 0.1], index=[10, 20])
    y = pd.Series([1, 0], index=[20, 10])
    with pytest.raises(ValueError, match="different indices"):
        precision_at_k(s, y, 1)
    # Same index -> fine.
    assert precision_at_k(s, pd.Series([1, 0], index=[10, 20]), 1) == 1.0


# --------------------------------------------------------------------------- #
# Peer groups
# --------------------------------------------------------------------------- #
def _peer_toy():
    # Group A: 4 rows, 1 positive (at rank 2)  -> evaluated
    # Group B: 2 rows                          -> too_small (min_size=3)
    # Group C: 4 rows, 0 positives             -> no_positives
    # Group D: 3 rows, 2 positives (ranks 1,3) -> evaluated
    groups = ["A"] * 4 + ["B"] * 2 + ["C"] * 4 + ["D"] * 3
    scores = [0.9, 0.8, 0.2, 0.1] + [0.5, 0.4] + [0.7, 0.6, 0.3, 0.05] + [0.95, 0.5, 0.15]
    labels = [0, 1, 0, 0] + [1, 0] + [0, 0, 0, 0] + [1, 0, 1]
    return scores, labels, groups


def test_peer_group_metrics_and_skipping():
    scores, labels, groups = _peer_toy()
    result = peer_group_summary(scores, labels, groups, ks=[1, 2], min_size=3)

    assert sorted(result.metrics["group"].unique()) == ["A", "D"]
    skipped = result.skipped.set_index("group")
    assert skipped.loc["B", "reason"] == "too_small"
    assert skipped.loc["B", "n"] == 2
    assert skipped.loc["C", "reason"] == "no_positives"
    assert skipped.loc["C", "n_positives"] == 0

    m = result.metrics.set_index(["group", "k_label"])
    # Group A: base rate 1/4. Top-1 = row 0 (neg); top-2 = rows 0, 1 (one positive).
    assert m.loc[("A", "1"), "precision"] == 0.0
    assert m.loc[("A", "2"), "precision"] == 0.5
    assert m.loc[("A", "2"), "recall"] == 1.0
    assert m.loc[("A", "2"), "lift"] == pytest.approx(0.5 / 0.25)  # group's own base rate
    # Group D: base rate 2/3. Top-1 = positive.
    assert m.loc[("D", "1"), "precision"] == 1.0
    assert m.loc[("D", "1"), "recall"] == 0.5
    assert m.loc[("D", "1"), "lift"] == pytest.approx(1.0 / (2 / 3))


def test_peer_group_matches_global_metrics_on_subset():
    scores, labels, groups = _peer_toy()
    result = peer_group_summary(scores, labels, groups, ks=[2], min_size=3)
    mask = np.asarray(groups) == "D"
    expected = summarize_at_k(np.asarray(scores)[mask], np.asarray(labels)[mask], [2])
    got = result.metrics[result.metrics["group"] == "D"].drop(columns="group")
    pd.testing.assert_frame_equal(got.reset_index(drop=True), expected)


def test_peer_group_k_clipped_to_group_size():
    scores, labels, groups = _peer_toy()
    result = peer_group_summary(scores, labels, groups, ks=[1000], min_size=3)
    m = result.metrics.set_index("group")
    assert m.loc["A", "k_used"] == 4
    assert m.loc["D", "k_used"] == 3
    assert m.loc["A", "recall"] == 1.0


def test_peer_group_min_positives():
    scores, labels, groups = _peer_toy()
    result = peer_group_summary(scores, labels, groups, ks=[1], min_size=3, min_positives=2)
    assert result.metrics["group"].unique().tolist() == ["D"]
    skipped = result.skipped.set_index("group")
    assert skipped.loc["A", "reason"] == "too_few_positives"


def test_peer_group_all_skipped_returns_empty_metrics():
    scores, labels, groups = _peer_toy()
    result = peer_group_summary(scores, labels, groups, ks=[1], min_size=100)
    assert result.metrics.empty
    assert "group" in result.metrics.columns
    assert len(result.skipped) == 4
    assert set(result.skipped["reason"]) == {"too_small"}


def test_peer_group_output_is_sorted_and_deterministic():
    scores, labels, groups = _peer_toy()
    rev = slice(None, None, -1)
    result = peer_group_summary(scores[rev], labels[rev], groups[rev], ks=[1], min_size=3)
    assert result.metrics["group"].tolist() == ["A", "D"]
    assert result.skipped["group"].tolist() == ["B", "C"]


def test_peer_group_validation():
    scores, labels, groups = _peer_toy()
    with pytest.raises(ValueError, match="missing values"):
        peer_group_summary(scores, labels, groups[:-1] + [None], ks=[1], min_size=3)
    with pytest.raises(ValueError, match="length mismatch"):
        peer_group_summary(scores, labels, groups[:-1], ks=[1], min_size=3)
    with pytest.raises(ValueError, match="min_size"):
        peer_group_summary(scores, labels, groups, ks=[1], min_size=0)


def test_peer_group_flags_k_covering_whole_group():
    scores, labels, groups = _peer_toy()
    result = peer_group_summary(scores, labels, groups, ks=[3, 1000], min_size=3)
    m = result.metrics.set_index(["group", "k_label"])
    assert not m.loc[("A", "3"), "k_covers_all"]  # 3 of 4 rows
    assert m.loc[("D", "3"), "k_covers_all"]  # 3 of 3 rows
    assert m.loc[("A", "1000"), "k_covers_all"]


@pytest.mark.parametrize(
    "labels",
    [
        pd.Series([0, 1, 0], dtype="Int64"),
        pd.Series([False, True, False], dtype="boolean"),
        pd.Series([0.0, 1.0, 0.0], dtype="Float64"),
        pd.Series([0, 1, 0], dtype=object),
    ],
    ids=["Int64", "boolean", "Float64", "object"],
)
def test_pandas_nullable_and_object_labels_accepted(labels):
    assert precision_at_k([0.3, 0.2, 0.1], labels, 2) == 0.5


def test_pandas_nullable_scores_accepted_and_missing_rejected():
    assert precision_at_k(pd.Series([0.3, 0.2, 0.1], dtype="Float64"), [0, 1, 0], 1) == 0.0
    assert precision_at_k(pd.Series([0.3, 0.2, 0.1], dtype=object), [0, 1, 0], 1) == 0.0
    with pytest.raises(ValueError, match="NaN/inf"):
        precision_at_k(pd.Series([0.3, None, 0.1], dtype="Float64"), [0, 1, 0], 1)
    with pytest.raises(ValueError, match="NaN"):
        precision_at_k([0.3, 0.2, 0.1], pd.Series([0, None, 0], dtype="Int64"), 1)
    with pytest.raises(ValueError, match="binary"):
        precision_at_k([0.3, 0.2, 0.1], pd.Series(["0", "1", "0"], dtype=object), 1)
