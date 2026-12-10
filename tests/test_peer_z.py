"""Synthetic-data tests for src.model.peer_z and src.model.iforest (no real CMS data)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.eval.baselines import MAD_SCALE
from src.features.build import ENTITY_COL, FEATURES, NPI_COL, SPECIALTY_COL, YEAR_COL
from src.model.iforest import isolation_forest_scores
from src.model.peer_z import LOG_FEATURES, MODEL_FEATURES, PeerZModel, main


def feature_table(year=2022, sizes=None, seed=0):
    """Feature-table rows like build_features' output: lognormal ratios, peers by specialty."""
    sizes = sizes or {"Dermatology": 60, "Cardiology": 60, "Rare": 5}
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for spec, n in sizes.items():
        base = {"Dermatology": 1.0, "Cardiology": 3.0, "Rare": 2.0}.get(spec, 1.5)
        for _ in range(n):
            row = {NPI_COL: f"1{year % 100:02d}{k:07d}", YEAR_COL: year, SPECIALTY_COL: spec, ENTITY_COL: "I"}
            for f in FEATURES:
                row[f] = float(rng.uniform(0.05, 0.3)) if f == "drug_pymt_share" else float(base * rng.lognormal(0, 0.2))
            rows.append(row)
            k += 1
    return pd.DataFrame(rows)


def one(npi, specialty="Dermatology", ent="I", year=2024, **feats):
    row = {NPI_COL: npi, YEAR_COL: year, SPECIALTY_COL: specialty, ENTITY_COL: ent}
    row.update({f: feats.get(f, 1.0 if f != "drug_pymt_share" else 0.15) for f in FEATURES})
    return row


@pytest.fixture
def model():
    return PeerZModel().fit(feature_table())


def test_provider_far_above_peers_ranks_first_and_far_below_scores_zero(model):
    test = pd.DataFrame(
        [one("1999999990"), one("1999999991", stdzd_pymt_per_bene=8.0, markup=8.0), one("1999999992", **dict.fromkeys(FEATURES, 0.01))]
    )
    s = model.score(test).set_index(NPI_COL)["score"]
    assert s.idxmax() == "1999999991"
    assert s["1999999992"] == 0.0  # below peers on everything: upper tail only


def test_contributions_sum_to_score_and_match_clipped_mean_z(model):
    out = model.score(feature_table(year=2024, seed=1))
    contrib = out[[f"contrib_{f}" for f in MODEL_FEATURES]].to_numpy()
    assert np.allclose(contrib.sum(axis=1), out["score"])
    assert (contrib >= 0).all()
    z = np.nan_to_num(out[[f"z_{f}" for f in MODEL_FEATURES]].to_numpy(), nan=0.0)
    assert np.allclose(np.clip(z, 0, model.z_cap).mean(axis=1), out["score"])


def test_z_uses_train_stats_only(model):
    train = feature_table()
    derm = train[train[SPECIALTY_COL] == "Dermatology"]
    x = np.log(derm["markup"])
    med, mad = x.median(), (x - x.median()).abs().median() * MAD_SCALE
    test = pd.DataFrame([one("1999999990", markup=2.5)])
    z = model.score(test)["z_markup"].iloc[0]
    assert z == pytest.approx((math.log(2.5) - med) / mad)
    # Scoring a row is independent of the other test rows.
    big = pd.concat([test, feature_table(year=2024, seed=7)], ignore_index=True)
    assert model.score(big)["z_markup"].iloc[0] == pytest.approx(z)


def test_small_new_and_unknown_groups_fall_back(model):
    test = pd.DataFrame(
        [
            one("1999999990", specialty="Dermatology"),
            one("1999999991", specialty="Rare"),  # 5 train peers < 30
            one("1999999992", specialty="Licensed Professional Counselor"),  # new in 2024
            one("1999999993", specialty="Licensed Professional Counselor", ent="O"),  # unknown entity type too
        ]
    )
    levels = model.score(test)["peer_level"].tolist()
    assert levels == ["group", "fallback", "fallback", "global"]


def test_zero_mad_group_is_dropped_to_fallback():
    train = feature_table()
    train.loc[train[SPECIALTY_COL] == "Cardiology", "markup"] = 3.0  # no spread
    m = PeerZModel().fit(train)
    assert "Cardiology" not in m.stats_["markup"]["group"].index
    assert "Cardiology" in m.stats_["srvcs_per_bene"]["group"].index


def test_missing_feature_contributes_zero(model):
    out = model.score(pd.DataFrame([one("1999999990", markup=float("nan"), stdzd_pymt_per_bene=9.0)]))
    assert math.isnan(out["z_markup"].iloc[0])
    assert out["contrib_markup"].iloc[0] == 0.0
    assert out["contrib_stdzd_pymt_per_bene"].iloc[0] > 0


def test_z_cap_limits_a_single_extreme_feature(model):
    out = model.score(pd.DataFrame([one("1999999990", markup=1e9)]))
    assert out["contrib_markup"].iloc[0] == pytest.approx(model.z_cap / len(MODEL_FEATURES))
    uncapped = PeerZModel(z_cap=None).fit(feature_table()).score(pd.DataFrame([one("1999999990", markup=1e9)]))
    assert uncapped["contrib_markup"].iloc[0] > out["contrib_markup"].iloc[0]


def test_reasons_are_top_contributions_and_na_when_nothing_is_above_peers(model):
    test = pd.DataFrame([one("1999999990", markup=20.0, srvcs_per_bene=4.0), one("1999999991", **dict.fromkeys(FEATURES, 0.01))])
    out = model.score(test)
    assert out.loc[0, "reason_1"] == "markup"
    assert out.loc[0, "reason_2"] == "srvcs_per_bene"
    assert out[["reason_1", "reason_2", "reason_3"]].iloc[1].isna().all()


def test_output_order_and_non_unique_index(model):
    test = pd.concat([feature_table(year=2024, seed=2)] * 2)  # duplicate index labels
    out = model.score(test)
    assert len(out) == len(test)
    assert out[NPI_COL].tolist() == test[NPI_COL].tolist()


def test_score_before_fit_and_bad_min_peers_raise():
    with pytest.raises(RuntimeError, match="not fitted"):
        PeerZModel().score(feature_table())
    with pytest.raises(ValueError):
        PeerZModel(min_peers=1).fit(feature_table())


def test_stats_frame_lists_every_level(model):
    st = model.stats_frame()
    assert set(st["level"]) == {"group", "fallback", "global"}
    assert set(st["feature"]) == set(MODEL_FEATURES)
    assert (st["scale"] > 0).all()
    assert "Rare" not in set(st.loc[st["level"] == "group", "key"])


def test_log_features_exclude_shares():
    assert "drug_pymt_share" not in LOG_FEATURES
    assert "markup" in LOG_FEATURES


def test_drug_share_is_not_a_model_feature():
    assert "drug_pymt_share" in FEATURES  # still computed by M3
    assert "drug_pymt_share" not in MODEL_FEATURES
    assert len(MODEL_FEATURES) == 5


def test_realistic_mostly_zero_drug_share_does_not_break_fit():
    # Real CY2022: ~76% of providers bill no Part B drugs, so the share's MAD is 0
    # in most specialties and nationally. The default model must still fit and score.
    train = feature_table()
    rng = np.random.default_rng(3)
    train["drug_pymt_share"] = np.where(rng.random(len(train)) < 0.76, 0.0, rng.uniform(0, 0.5, len(train)))
    model = PeerZModel().fit(train)
    out = model.score(feature_table(year=2024, seed=4))
    assert "z_drug_pymt_share" not in out.columns
    assert np.isfinite(out["score"]).all()
    # Including it explicitly reproduces the failure Jakub saw on real data.
    with pytest.raises(ValueError, match="no spread"):
        PeerZModel(features=FEATURES).fit(train)


def test_cli_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for year in (2022, 2024):
        for i in range(40):
            rows.append({
                NPI_COL: f"1{year % 100:02d}{i:07d}", YEAR_COL: year, SPECIALTY_COL: "Dermatology", ENTITY_COL: "I",
                "Tot_Benes": 100.0, "Tot_Srvcs": float(rng.integers(150, 450)),
                "Tot_Sbmtd_Chrg": float(rng.integers(40_000, 80_000)), "Tot_Mdcr_Alowd_Amt": 20_000.0,
                "Tot_Mdcr_Pymt_Amt": 15_000.0, "Tot_Mdcr_Stdzd_Amt": float(rng.integers(10_000, 20_000)),
                "Drug_Mdcr_Pymt_Amt": float(rng.integers(0, 3_000)), "Bene_Avg_Risk_Scre": float(rng.uniform(0.8, 2.5)),
            })
    src = tmp_path / "partb.parquet"
    pd.DataFrame(rows).to_parquet(src, index=False)
    out = tmp_path / "scores.parquet"
    main(["--partb", str(src), "--out", str(out)])
    scores = pd.read_parquet(out)
    assert len(scores) == 40
    assert (scores[YEAR_COL] == 2024).all()
    assert scores["score"].is_monotonic_decreasing
    assert (tmp_path / "scores_fitted_stats.csv").exists()


def test_cli_peer_year_scored_ignores_a_price_change_between_years(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for year, price in ((2022, 1.0), (2024, 2.7)):  # whole specialty's payments rise 2.7x
        for i in range(60):
            benes = float(rng.integers(50, 300))
            rows.append({
                NPI_COL: f"1{year % 100:02d}{i:07d}", YEAR_COL: year, SPECIALTY_COL: "CENTRALIZED FLU", ENTITY_COL: "O",
                "Tot_Benes": benes, "Tot_Srvcs": benes * rng.uniform(1, 1.5),
                "Tot_Sbmtd_Chrg": benes * rng.uniform(40, 60), "Tot_Mdcr_Alowd_Amt": benes * rng.uniform(20, 30),
                "Tot_Mdcr_Pymt_Amt": benes * rng.uniform(15, 25) * price,
                "Tot_Mdcr_Stdzd_Amt": benes * rng.uniform(15, 25) * price,
                "Drug_Mdcr_Pymt_Amt": 0.0, "Bene_Avg_Risk_Scre": rng.uniform(0.8, 2.5),
            })
    src = tmp_path / "partb.parquet"
    pd.DataFrame(rows).to_parquet(src, index=False)
    same, train = tmp_path / "same.parquet", tmp_path / "train.parquet"
    main(["--partb", str(src), "--out", str(same)])
    main(["--partb", str(src), "--out", str(train), "--peer-year", "train"])
    z_same = pd.read_parquet(same)["z_stdzd_pymt_per_bene"]
    z_train = pd.read_parquet(train)["z_stdzd_pymt_per_bene"]
    assert abs(z_same.median()) < 0.5  # centred on its own year
    assert z_train.median() > 2  # the whole specialty looks "above peers"


def test_isolation_forest_is_deterministic_and_flags_an_obvious_outlier():
    train = feature_table()
    test = pd.DataFrame([one("1999999990"), one("1999999991", **dict.fromkeys(FEATURES, 50.0))])
    a = isolation_forest_scores(train, test, seeds=(0, 1))
    b = isolation_forest_scores(train, test, seeds=(0, 1))
    pd.testing.assert_series_equal(a, b)
    assert a.index.tolist() == ["1999999990", "1999999991"]
    assert a["1999999991"] > a["1999999990"]
