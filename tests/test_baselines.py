"""Toy-data tests for src.eval.baselines (no real CMS/LEIE data)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.eval.baselines import (
    MAD_SCALE,
    NPI_COL,
    PAYMENT_COL,
    SPECIALTY_COL,
    STATE_COL,
    peer_zscore_baseline,
    random_baseline,
    total_payment_baseline,
)


def toy(n_derm=5, n_card=3):
    rows = []
    for i in range(n_derm):
        rows.append((f"10000000{i:02d}", "Dermatology", "TX" if i % 2 else "CA", 100.0 * (i + 1)))
    for i in range(n_card):
        rows.append((f"20000000{i:02d}", "Cardiology", "TX", 1000.0 * (i + 1)))
    return pd.DataFrame(rows, columns=[NPI_COL, SPECIALTY_COL, STATE_COL, PAYMENT_COL])


# ---------- shared contract ----------

@pytest.mark.parametrize(
    "fn",
    [
        random_baseline,
        total_payment_baseline,
        lambda d: peer_zscore_baseline(d, min_size=2),
    ],
)
def test_contract_index_is_string_npi_and_input_not_mutated(fn):
    df = toy()
    before = df.copy()
    s = fn(df)
    assert isinstance(s, pd.Series)
    assert s.index.name == NPI_COL
    assert str(s.index.dtype) == "string"
    assert list(s.index) == df[NPI_COL].tolist()
    assert s.dtype == "float64"
    assert s.name
    pd.testing.assert_frame_equal(df, before)


def test_integer_npis_become_strings():
    df = toy()
    df[NPI_COL] = df[NPI_COL].astype("int64")
    s = total_payment_baseline(df)
    assert "1000000000" in s.index


@pytest.mark.parametrize("fn", [random_baseline, total_payment_baseline])
def test_duplicate_npi_raises(fn):
    df = toy()
    df.loc[1, NPI_COL] = df.loc[0, NPI_COL]
    with pytest.raises(ValueError, match="Duplicate"):
        fn(df)


def test_missing_npi_raises():
    df = toy()
    df.loc[0, NPI_COL] = None
    with pytest.raises(ValueError):
        random_baseline(df)


def test_missing_npi_column_raises():
    with pytest.raises(KeyError):
        random_baseline(toy().drop(columns=[NPI_COL]))


# ---------- random ----------

def test_random_reproducible_and_seed_dependent():
    df = toy()
    a, b, c = random_baseline(df, seed=1), random_baseline(df, seed=1), random_baseline(df, seed=2)
    pd.testing.assert_series_equal(a, b)
    assert not np.allclose(a.to_numpy(), c.to_numpy())
    assert ((a >= 0) & (a < 1)).all()
    assert a.name == "random_seed1"


def test_random_independent_of_row_order():
    df = toy()
    shuffled = df.sample(frac=1, random_state=3)
    a = random_baseline(df, seed=7)
    b = random_baseline(shuffled, seed=7)
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())


# ---------- total payment ----------

def test_total_payment_default_column_equals_values():
    df = toy()
    s = total_payment_baseline(df)
    assert s.tolist() == df[PAYMENT_COL].tolist()
    assert s.idxmax() == "2000000002"


def test_total_payment_custom_column_and_coercion():
    df = toy()
    df["Tot_Srvcs"] = ["5", "x", "7", None, "9", "1", "2", "3"]
    s = total_payment_baseline(df, column="Tot_Srvcs")
    assert s.iloc[0] == 5.0
    assert math.isnan(s.iloc[1]) and math.isnan(s.iloc[3])


def test_total_payment_missing_column_raises():
    with pytest.raises(KeyError):
        total_payment_baseline(toy(), column="nope")


# ---------- peer z-score ----------

def test_classic_zscore_matches_hand_computation():
    df = toy()
    s = peer_zscore_baseline(df, robust=False, min_size=2)
    derm = df[df[SPECIALTY_COL] == "Dermatology"][PAYMENT_COL]
    expected = (derm - derm.mean()) / derm.std(ddof=1)
    np.testing.assert_allclose(s.iloc[:5].to_numpy(), expected.to_numpy())
    # Cardiology 1000/2000/3000: mean 2000, std 1000
    np.testing.assert_allclose(s.iloc[5:].to_numpy(), [-1.0, 0.0, 1.0])


def test_robust_zscore_matches_hand_computation():
    df = toy()  # derm payments 100..500: median 300, MAD 100
    s = peer_zscore_baseline(df, robust=True, min_size=2)
    np.testing.assert_allclose(
        s.iloc[:5].to_numpy(), np.array([-2, -1, 0, 1, 2]) / MAD_SCALE
    )


def test_zscore_is_signed_above_peers_is_riskier():
    s = peer_zscore_baseline(toy(), min_size=2)
    assert s["1000000004"] > 0 > s["1000000000"]


def test_peer_scaling_removes_specialty_level():
    # Cardiology pays 10x more, but within-group positions are comparable:
    # the top cardiologist must NOT dominate just for being expensive.
    s = peer_zscore_baseline(toy(), robust=False, min_size=2)
    assert s["1000000004"] > s["2000000002"]


def test_robust_resists_outlier():
    df = pd.DataFrame(
        {
            NPI_COL: [str(1000000000 + i) for i in range(6)],
            SPECIALTY_COL: ["A"] * 6,
            PAYMENT_COL: [10, 11, 12, 13, 14, 10_000],
        }
    )
    rob = peer_zscore_baseline(df, robust=True, min_size=2)
    cls = peer_zscore_baseline(df, robust=False, min_size=2)
    assert rob.idxmax() == "1000000005"
    # Classic std is inflated by the outlier -> outlier z bounded ~ (n-1)/sqrt(n)
    assert cls.iloc[5] < 2.1
    assert rob.iloc[5] > 100


def test_min_size_counts_non_null_values_and_gives_nan():
    df = toy()
    s = peer_zscore_baseline(df, min_size=4)
    assert s.iloc[5:].isna().all()  # cardiology has 3 < 4
    assert s.iloc[:5].notna().all()
    df.loc[0:1, PAYMENT_COL] = np.nan  # derm now has 3 non-null values
    s2 = peer_zscore_baseline(df, min_size=4)
    assert s2.isna().all()


def test_global_fallback_scores_small_groups_against_population():
    df = toy()
    s = peer_zscore_baseline(df, robust=False, min_size=4, fallback="global")
    pop = df[PAYMENT_COL]
    expected = (pop.iloc[5:] - pop.mean()) / pop.std(ddof=1)
    np.testing.assert_allclose(s.iloc[5:].to_numpy(), expected.to_numpy())
    # large group still uses its own peers
    derm = pop.iloc[:5]
    np.testing.assert_allclose(
        s.iloc[:5].to_numpy(), ((derm - derm.mean()) / derm.std(ddof=1)).to_numpy()
    )


def test_specialty_by_state_groups():
    df = toy()
    s = peer_zscore_baseline(df, group_cols=[SPECIALTY_COL, STATE_COL], robust=False, min_size=2)
    # Derm CA = rows 0,2,4 -> 100,300,500 -> z -1,0,1 ; Derm TX = rows 1,3 -> 200,400
    np.testing.assert_allclose(s.iloc[[0, 2, 4]].to_numpy(), [-1.0, 0.0, 1.0])
    np.testing.assert_allclose(s.iloc[[1, 3]].to_numpy(), [-1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert "x" in s.name and STATE_COL in s.name


def test_zero_spread_group_is_nan():
    df = pd.DataFrame(
        {
            NPI_COL: ["1", "2", "3", "4"],
            SPECIALTY_COL: ["A"] * 4,
            PAYMENT_COL: [5, 5, 5, 9],  # MAD = 0, std > 0
        }
    )
    assert peer_zscore_baseline(df, robust=True, min_size=2).isna().all()
    assert peer_zscore_baseline(df, robust=False, min_size=2).notna().all()
    df[PAYMENT_COL] = 7
    assert peer_zscore_baseline(df, robust=False, min_size=2).isna().all()


def test_missing_group_key_is_nan_even_with_global_fallback():
    df = toy()
    df.loc[0, SPECIALTY_COL] = None
    s = peer_zscore_baseline(df, min_size=2, fallback="global")
    assert math.isnan(s.iloc[0])
    assert s.iloc[1:].notna().all()


def test_log1p_option():
    df = toy()
    s = peer_zscore_baseline(df, robust=False, min_size=2, log1p=True)
    derm = np.log1p(df[PAYMENT_COL].iloc[:5])
    np.testing.assert_allclose(
        s.iloc[:5].to_numpy(), ((derm - derm.mean()) / derm.std(ddof=1)).to_numpy()
    )


def test_index_not_default_range_is_handled():
    df = toy()
    df.index = range(100, 100 + len(df))
    a = peer_zscore_baseline(df, min_size=2)
    b = peer_zscore_baseline(df.reset_index(drop=True), min_size=2)
    pd.testing.assert_series_equal(a, b)


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"fallback": "parent"}, ValueError),
        ({"min_size": 1}, ValueError),
        ({"group_cols": []}, ValueError),
        ({"group_cols": ["nope"]}, KeyError),
        ({"column": "nope"}, KeyError),
    ],
)
def test_bad_arguments_raise(kwargs, exc):
    with pytest.raises(exc):
        peer_zscore_baseline(toy(), **kwargs)


def test_rank_unscored_last_keeps_population_and_ranks_bottom():
    from src.eval.baselines import rank_unscored_last
    from src.eval.metrics import recall_at_k

    s = pd.Series([3.0, np.nan, 1.0, np.inf, 2.0], index=list("abcde"))
    out = rank_unscored_last(s)
    assert len(out) == 5
    assert np.isfinite(out).all()
    assert out["b"] < 1.0 and out["d"] < 1.0
    # positive hidden in an unscored row is still counted in recall's denominator
    y = [1, 1, 0, 0, 0]
    assert recall_at_k(out.to_numpy(), y, 1) == 0.5


def test_rank_unscored_last_all_nan():
    from src.eval.baselines import rank_unscored_last

    out = rank_unscored_last(pd.Series([np.nan, np.nan]))
    assert (out == 0.0).all()
