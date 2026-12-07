"""Toy-data tests for src.features.build (no real CMS data)."""

import math

import pandas as pd
import pytest

from src.features.build import CONTEXT_COLS, FEATURES, ID_COLS, NPI_COL, YEAR_COL, build_features


def partb_row(npi="1000000004", year=2022, specialty="Dermatology", ent="I", benes=100.0, srvcs=300.0,
              sbmtd=60_000.0, alowd=20_000.0, pymt=15_000.0, stdzd=16_000.0, drug=1_500.0, risk=1.6):
    return {
        "Rndrng_NPI": npi, "year": year, "Rndrng_Prvdr_Type": specialty, "Rndrng_Prvdr_Ent_Cd": ent,
        "Tot_Benes": benes, "Tot_Srvcs": srvcs, "Tot_Sbmtd_Chrg": sbmtd, "Tot_Mdcr_Alowd_Amt": alowd,
        "Tot_Mdcr_Pymt_Amt": pymt, "Tot_Mdcr_Stdzd_Amt": stdzd, "Drug_Mdcr_Pymt_Amt": drug,
        "Bene_Avg_Risk_Scre": risk,
    }


def test_hand_computed_features():
    out = build_features(pd.DataFrame([partb_row()]))
    r = out.iloc[0]
    assert r["srvcs_per_bene"] == pytest.approx(3.0)
    assert r["stdzd_pymt_per_bene"] == pytest.approx(160.0)
    assert r["stdzd_pymt_per_srvc"] == pytest.approx(16_000 / 300)
    assert r["markup"] == pytest.approx(3.0)
    assert r["drug_pymt_share"] == pytest.approx(0.1)
    assert r["risk_adj_pymt_per_bene"] == pytest.approx(100.0)


def test_output_columns_and_no_volume_features():
    out = build_features(pd.DataFrame([partb_row()]))
    assert list(out.columns) == [*ID_COLS, *CONTEXT_COLS, *FEATURES]
    assert not set(FEATURES) & {"Tot_Benes", "Tot_Srvcs", "Tot_Mdcr_Pymt_Amt"}
    assert out[NPI_COL].iloc[0] == "1000000004"
    assert out[YEAR_COL].iloc[0] == 2022


def test_bad_denominators_and_suppressed_drug_become_nan():
    rows = [
        partb_row(npi="1000000004", alowd=0.0, risk=0.0),
        partb_row(npi="2000000002", drug=None),  # suppressed '*'/'#' arrives blank
        partb_row(npi="1234567893", srvcs=-5.0),
    ]
    out = build_features(pd.DataFrame(rows)).set_index(NPI_COL)
    assert math.isnan(out.loc["1000000004", "markup"])
    assert math.isnan(out.loc["1000000004", "risk_adj_pymt_per_bene"])
    assert math.isnan(out.loc["2000000002", "drug_pymt_share"])
    assert math.isnan(out.loc["1234567893", "stdzd_pymt_per_srvc"])
    assert out.loc["2000000002", "markup"] == pytest.approx(3.0)


def test_zero_drug_payment_is_zero_share_not_nan():
    out = build_features(pd.DataFrame([partb_row(drug=0.0)]))
    assert out["drug_pymt_share"].iloc[0] == 0.0


def test_string_numbers_and_int_npi_are_accepted():
    row = partb_row()
    row = {k: (str(v) if isinstance(v, float) else v) for k, v in row.items()}
    row["Rndrng_NPI"] = 1000000004
    out = build_features(pd.DataFrame([row]))
    assert out[NPI_COL].iloc[0] == "1000000004"
    assert out["markup"].iloc[0] == pytest.approx(3.0)


def test_input_not_mutated():
    df = pd.DataFrame([partb_row(), partb_row(npi="2000000002")])
    before = df.copy()
    build_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_duplicate_provider_year_raises_but_same_npi_other_year_is_fine():
    with pytest.raises(ValueError, match="duplicate"):
        build_features(pd.DataFrame([partb_row(), partb_row()]))
    out = build_features(pd.DataFrame([partb_row(year=2022), partb_row(year=2024)]))
    assert len(out) == 2


def test_missing_column_and_missing_npi_raise():
    df = pd.DataFrame([partb_row()]).drop(columns="Bene_Avg_Risk_Scre")
    with pytest.raises(KeyError, match="Bene_Avg_Risk_Scre"):
        build_features(df)
    with pytest.raises(ValueError, match="missing"):
        build_features(pd.DataFrame([partb_row(npi=None)]))
