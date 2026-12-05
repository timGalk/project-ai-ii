"""Tests for R1-R3 data validation utilities, research deliverables, and cached validation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from research.scripts.r1_r3.validate_r1_cms import luhn_npi
from research.scripts.r1_r3.validate_r2_leie_nppes import norm_excl_code, norm_text

REPO_ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = REPO_ROOT / "data" / "interim" / "r1_r3"


def test_luhn_npi_valid_and_invalid():
    # Real validated CMS/LEIE NPIs
    assert luhn_npi("1003000126") is True
    assert luhn_npi("1629407069") is True
    assert luhn_npi("1780665430") is True
    # Placeholders, wrong check digit, wrong prefix, wrong length
    assert luhn_npi("0000000000") is False
    assert luhn_npi("0") is False
    assert luhn_npi("") is False
    assert luhn_npi("1003000127") is False  # bad check digit
    assert luhn_npi("3003000122") is False  # must start with 1 or 2
    assert luhn_npi("100300012") is False


def test_leie_code_and_text_normalizers():
    assert norm_excl_code("1128Aa") == "1128aa"
    assert norm_excl_code("  BRCH   CIA ") == "brch cia"
    assert norm_excl_code("1128a1") == "1128a1"
    assert norm_text("Enkeshafi, Jr.") == "ENKESHAFI JR"
    assert norm_text(None) == ""


def test_leie_date_zero_parsing_gotcha():
    raw = pd.Series(["20241219", "0", "", "19770701"])
    parsed = pd.to_datetime(raw.replace({"0": pd.NA, "": pd.NA}), format="%Y%m%d", errors="coerce")
    assert parsed.iloc[0] == pd.Timestamp("2024-12-19")
    assert pd.isna(parsed.iloc[1])
    assert pd.isna(parsed.iloc[2])
    assert parsed.iloc[3] == pd.Timestamp("1977-07-01")


def test_r1_r3_research_documents_complete():
    data_md = (REPO_ROOT / "research" / "data.md").read_text()
    assert "## §CMS (R1)" in data_md
    assert "## §LEIE/NPPES (R2)" in data_md
    assert "## §3rd-party (R3)" in data_md
    # Done-when checks for R1, R2, R3
    assert "CY2022" in data_md and "CY2024" in data_md
    assert "Rndrng_NPI" in data_md and "Rndrng_Prvdr_Last_Org_Name" in data_md
    assert "10.71%" in data_md
    assert "Tier 1" in data_md and "Tier 2" in data_md
    assert "Reference only" in data_md and "Drop" in data_md

    for fname in ("data_cms.md", "data_leie_nppes.md", "data_third_party.md"):
        p = REPO_ROOT / "research" / fname
        assert p.exists() and p.stat().st_size > 1000


@pytest.mark.skipif(not (INTERIM_DIR / "r1_validation_report.json").exists(), reason="Local validation cache absent")
def test_cached_r1_cms_validation_invariants():
    r1 = json.loads((INTERIM_DIR / "r1_validation_report.json").read_text())
    prov_years = sorted({row["year"] for row in r1["catalog"]["partb_provider"]["years_table"]})
    svc_years = sorted({row["year"] for row in r1["catalog"]["partb_service"]["years_table"]})
    assert prov_years == list(range(2013, 2025))
    assert svc_years == list(range(2013, 2025))
    assert len(r1["catalog"]["partb_provider"]["latest_columns"]) == 81
    assert len(r1["catalog"]["partb_service"]["latest_columns"]) == 28

    for sample_name, s in r1["samples"].items():
        assert s["luhn_pass_rate"] == 1.0, sample_name
        assert s["benes_lt_11_count"] == 0, sample_name
        assert s["Tot_Benes_min"] >= 11.0, sample_name
        if "negative_pymt_count" in s:
            assert s["negative_pymt_count"] == 0, sample_name


@pytest.mark.skipif(not (INTERIM_DIR / "r2_validation_report.json").exists(), reason="Local validation cache absent")
def test_cached_r2_leie_nppes_validation_invariants():
    r2 = json.loads((INTERIM_DIR / "r2_validation_report.json").read_text())
    leie = r2["leie"]
    assert len(leie["columns"]) == 18
    assert leie["unparseable_excldate"] == 0
    assert leie["reindate_nonzero"] == 0
    assert leie["valid_10dig_npi_count"] == leie["valid_luhn_npi_count"]
    assert 10.0 <= leie["valid_luhn_npi_pct"] <= 12.0

    tiers = r2["nppes_and_matching"]["ground_truth_benchmark_ind"]["tiers"]
    assert tiers["T1_exact_last_first_mi_zip5"]["precision"] >= 0.95
    assert tiers["T4_exact_last_first_city_state"]["precision"] >= 0.95
