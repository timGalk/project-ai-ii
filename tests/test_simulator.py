"""Tests for the what-if simulator's feature construction (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from dashboard import simulator as sim
from src.features.build import build_features
from src.model.peer_z import PeerZModel
from src.model.supervised import supervised_features


def _partb(n=240, seed=0):
    rng = np.random.default_rng(seed)
    benes = rng.integers(11, 2000, n).astype(float)
    srvcs = benes * rng.lognormal(1.5, 0.6, n)
    std = srvcs * rng.lognormal(3.5, 0.5, n)
    pay = std * rng.uniform(0.9, 1.1, n)
    allowed = pay / 0.8
    return pd.DataFrame({
        "Rndrng_NPI": [f"1{i:09d}" for i in range(n)], "year": 2024,
        "Rndrng_Prvdr_Type": np.where(np.arange(n) % 2, "CARDIOLOGY", "FAMILY PRACTICE"),
        "Rndrng_Prvdr_Ent_Cd": np.where(np.arange(n) % 17 == 0, "O", "I"),
        "Tot_Benes": benes, "Tot_Srvcs": srvcs, "Tot_Sbmtd_Chrg": allowed * rng.uniform(1.5, 5, n),
        "Tot_Mdcr_Alowd_Amt": allowed, "Tot_Mdcr_Pymt_Amt": pay, "Tot_Mdcr_Stdzd_Amt": std,
        "Drug_Mdcr_Pymt_Amt": np.where(rng.random(n) < 0.3, np.nan, pay * rng.uniform(0, 0.4, n)),
        "Bene_Avg_Risk_Scre": rng.uniform(0.6, 3.0, n),
    })


def test_model_matrix_reproduces_supervised_features_exactly():
    feats = build_features(_partb())
    expected = supervised_features(feats)
    got = sim.model_matrix(feats, PeerZModel(z_cap=None).fit(feats))
    pd.testing.assert_frame_equal(got, expected)


def test_profile_round_trips_to_the_entered_ratios():
    p = sim.Profile("CARDIOLOGY", False, patients=500, services_per_patient=12.5, payment_per_service=48.0,
                    markup=3.2, drug_share=0.15, risk_score=1.7, pay_to_std=0.97, pay_to_allowed=0.79)
    f = build_features(sim.to_partb_row(p)).iloc[0]
    assert f["Tot_Benes"] == 500
    assert f["srvcs_per_bene"] == pytest.approx(12.5)
    assert f["stdzd_pymt_per_srvc"] == pytest.approx(48.0)
    assert f["markup"] == pytest.approx(3.2)
    assert f["drug_pymt_share"] == pytest.approx(0.15)
    assert f["risk_adj_pymt_per_bene"] == pytest.approx(12.5 * 48.0 / 1.7)
    assert f["Rndrng_Prvdr_Ent_Cd"] == "I"


def test_plain_names_cover_every_model_column():
    feats = build_features(_partb())
    for col in supervised_features(feats).columns:
        assert sim.plain_name(col)
