"""Toy-data tests for src.data.clean (no real CMS data)."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.data import clean
from src.features.build import build_features


def raw_row(npi="1000000004", benes="20", drug_ind="", **over):
    """One raw CMS row: every kept column as a string, like pd.read_csv(dtype=str)."""
    row = {c: "1" for c in clean.NUMERIC_COLS}
    row.update({c: "x" for c in clean.TEXT_COLS})
    row.update(
        {
            "Rndrng_NPI": npi,
            "Rndrng_Prvdr_Last_Org_Name": " Smith ",
            "Rndrng_Prvdr_MI": "",
            "Rndrng_Prvdr_Type": "Internal Medicine",
            "Rndrng_Prvdr_Ent_Cd": "I",
            "Rndrng_Prvdr_State_FIPS": "06",
            "Rndrng_Prvdr_Zip5": "02134",
            "Rndrng_Prvdr_RUCA": "1.1",
            "Tot_Benes": benes,
            "Tot_Mdcr_Pymt_Amt": "1234.5",
            "Drug_Sprsn_Ind": drug_ind,
            "Med_Sprsn_Ind": {"": "", "*": "#", "#": "*"}[drug_ind],
            "Bene_Avg_Risk_Scre": "1.5",
        }
    )
    if drug_ind:
        row.update({c: "" for c in clean.SPLIT_COLS})
    row.update(over)
    return row


def raw_frame(*rows):
    return pd.DataFrame(list(rows), dtype=str)


def test_clean_year_types_text_and_suppression():
    out = clean.clean_year(raw_frame(raw_row(), raw_row(npi="2000000002", drug_ind="*")), 2024)
    assert len(out.columns) == 33 + 2  # 33 CMS columns + year + drug_suppressed
    r = out.iloc[0]
    assert r["Rndrng_NPI"] == "1000000004" and out["Rndrng_NPI"].dtype == "string"
    assert r["year"] == 2024
    assert r["Rndrng_Prvdr_Last_Org_Name"] == "SMITH"
    assert r["Rndrng_Prvdr_Type"] == "INTERNAL MEDICINE"
    assert pd.isna(r["Rndrng_Prvdr_MI"])
    # Codes stay strings with leading zeros
    assert (r["Rndrng_Prvdr_State_FIPS"], r["Rndrng_Prvdr_Zip5"], r["Rndrng_Prvdr_RUCA"]) == ("06", "02134", "1.1")
    assert out["Tot_Mdcr_Pymt_Amt"].dtype == "float64" and r["Tot_Mdcr_Pymt_Amt"] == 1234.5
    # Suppression: flag set, split stays NaN (never 0)
    assert out["drug_suppressed"].tolist() == [False, True]
    assert out.loc[1, list(clean.SPLIT_COLS)].isna().all()
    clean.validate(out)


def test_clean_year_rejects_non_numeric_amounts():
    with pytest.raises(ValueError):
        clean.clean_year(raw_frame(raw_row(Tot_Srvcs="12a")), 2022)


def test_clean_year_requires_all_columns():
    with pytest.raises(KeyError, match="Bene_Dual_Cnt"):
        clean.clean_year(raw_frame(raw_row()).drop(columns="Bene_Dual_Cnt"), 2022)


@pytest.mark.parametrize(
    ("rows", "msg"),
    [
        ((raw_row(), raw_row()), "duplicate"),
        ((raw_row(npi="123"),), "not 10 digits"),
        ((raw_row(benes="10"),), "Tot_Benes < 11"),
        ((raw_row(Tot_Srvcs=""),), "nulls in Tot_"),
        ((raw_row(drug_ind="*", Drug_Mdcr_Pymt_Amt="0"),), "values present in suppressed rows"),
        ((raw_row(Med_Tot_Benes=""),), "blanks in unsuppressed rows"),
    ],
)
def test_validate_catches_each_rule(rows, msg):
    with pytest.raises(ValueError, match=msg):
        clean.validate(clean.clean_year(raw_frame(*rows), 2022))


def test_same_npi_in_two_years_is_fine():
    df = pd.concat([clean.clean_year(raw_frame(raw_row()), y) for y in (2022, 2024)], ignore_index=True)
    clean.validate(df)


def write_raw(raw_dir, rows_by_year, corrupt=None):
    raw_dir.mkdir(parents=True)
    files = {}
    for year, rows in rows_by_year.items():
        name = f"partb_provider_{year}.csv"
        raw_frame(*rows).assign(Extra_Col="ignored").to_csv(raw_dir / name, index=False)
        files[name] = {"sha256": hashlib.sha256((raw_dir / name).read_bytes()).hexdigest()}
    if corrupt:
        with (raw_dir / corrupt).open("a") as f:
            f.write("\n")
    (raw_dir / "manifest.json").write_text(json.dumps({"files": files}))


def test_run_end_to_end_feeds_build_features(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, {2022: [raw_row(), raw_row(npi="2000000002", drug_ind="*")], 2024: [raw_row()]})
    out_path = tmp_path / "processed" / "partb.parquet"
    clean.run(raw, out_path)

    df = pd.read_parquet(out_path)
    assert len(df) == 3 and "Extra_Col" not in df.columns
    assert df["Rndrng_NPI"].dtype == "string"
    feats = build_features(df)  # M3 accepts D2's output as-is
    assert np.isnan(feats.loc[(feats["Rndrng_NPI"] == "2000000002"), "drug_pymt_share"]).all()


def test_run_refuses_changed_raw_file(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, {2022: [raw_row()], 2024: [raw_row()]}, corrupt="partb_provider_2024.csv")
    with pytest.raises(ValueError, match="sha256"):
        clean.run(raw, tmp_path / "out.parquet")


def test_run_needs_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest"):
        clean.run(tmp_path, tmp_path / "out.parquet")
