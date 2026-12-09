"""Toy-data tests for src.data.quality (made-up names, no real LEIE/CMS rows)."""

import json

import pandas as pd
import pytest

from src.data import quality as q


def pair(**kw):
    row = {"leie_last": "", "leie_first": "", "leie_busname": "", "cms_last_org": "", "cms_first": ""}
    row.update(kw)
    return pd.Series(row)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (pair(leie_last="O'Neil", leie_first="Robert", cms_last_org="ONEIL", cms_first="ROBERT"), "match"),
        (pair(leie_last="Doe", leie_first="Robert", cms_last_org="DOE", cms_first="ROB"), "match"),  # nickname prefix
        (pair(leie_last="Doe", leie_first="Jane", cms_last_org="ROE", cms_first="JANE"), "check"),  # last name differs
        (pair(leie_last="Doe", leie_first="Jane", cms_last_org="DOE", cms_first="JOAN"), "check"),
        (pair(leie_busname="Acme Home Health LLC", cms_last_org="ACME HOME HEALTH, INC."), "match"),
        (pair(leie_busname="Acme Home Health LLC", cms_last_org="BETA CLINIC PC"), "check"),
    ],
)
def test_suggest(row, expected):
    assert q.suggest(row) == expected


def test_exact_ci():
    lo, hi = q.exact_ci(50, 50)
    assert hi == 1.0 and lo == pytest.approx(0.9289, abs=1e-3)  # 50/50 still has a lower bound below 95%
    lo, hi = q.exact_ci(0, 10)
    assert lo == 0.0 and 0 < hi < 0.4


def test_read_verdicts_requires_every_row(tmp_path):
    p = tmp_path / "ws.csv"
    npis = ["1000000004", "2000000002"]
    pd.DataFrame({"npi": npis, "verdict": [" Match ", ""]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="1 rows .* no valid verdict"):
        q.read_verdicts(p)
    pd.DataFrame({"npi": npis, "verdict": [" Match ", "unsure"]}).to_csv(p, index=False)
    assert q.read_verdicts(p)["verdict"].tolist() == ["match", "unsure"]


def test_read_verdicts_accepts_excel_semicolon_csv(tmp_path):
    p = tmp_path / "ws.csv"
    p.write_bytes(b"\xef\xbb\xbfnpi;leie_specialty;verdict;note\r\n1000000004;PHYSICIAN (MD, DO);match;a, b\r\n")
    ws = q.read_verdicts(p)
    assert ws.loc[0, "verdict"] == "match" and ws.loc[0, "note"] == "a, b"


def test_read_verdicts_rejects_reformatted_npis(tmp_path):
    p = tmp_path / "ws.csv"
    p.write_text("npi,verdict\n1.20516E+09,match\n")
    with pytest.raises(ValueError, match="10 digits"):
        q.read_verdicts(p)


def partb_row(npi, year, name, first, pay, srvcs=300.0, benes=100.0):
    return {
        "Rndrng_NPI": npi, "year": year, "Rndrng_Prvdr_Last_Org_Name": name, "Rndrng_Prvdr_First_Name": first,
        "Rndrng_Prvdr_State_Abrvtn": "TX", "Rndrng_Prvdr_City": "AUSTIN", "Rndrng_Prvdr_Type": "FAMILY PRACTICE",
        "Rndrng_Prvdr_Ent_Cd": "I", "Tot_Benes": benes, "Tot_Srvcs": srvcs, "Tot_Sbmtd_Chrg": 3 * pay,
        "Tot_Mdcr_Alowd_Amt": 1.2 * pay, "Tot_Mdcr_Pymt_Amt": pay, "Tot_Mdcr_Stdzd_Amt": pay,
        "Drug_Mdcr_Pymt_Amt": 0.0, "Bene_Avg_Risk_Scre": 1.2,
    }  # fmt: skip


def test_coverage_counts_providers_and_payment():
    partb = pd.DataFrame(
        [
            partb_row("1000000004", 2024, "A", "B", 900.0),
            partb_row("2000000002", 2024, "C", "D", 100.0, srvcs=0.0),  # srvcs 0 -> two features missing
        ]
    )
    cov = q.coverage(partb).iloc[0]
    assert cov["pct_providers_all_model_features"] == pytest.approx(50.0)
    assert cov["pct_payment_all_model_features"] == pytest.approx(90.0)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    cols = ["LASTNAME", "FIRSTNAME", "MIDNAME", "BUSNAME", "GENERAL", "SPECIALTY", "NPI", "CITY", "STATE",
            "EXCLTYPE", "EXCLDATE", "REINDATE"]  # fmt: skip
    leie = [
        ["DOE", "JANE", "", "", "PHYSICIAN (MD, DO)", "FAMILY PRACTICE", "1000000004", "AUSTIN", "TX", "1128a1", "20250101", "0"],
        ["ROE", "RICK", "", "", "PHYSICIAN (MD, DO)", "FAMILY PRACTICE", "2000000002", "DALLAS", "TX", "1128b7", "20250301", "0"],
        ["POE", "PAM", "", "", "NURSING", "NURSE", "1111111112", "WACO", "TX", "1128b4", "20250301", "0"],
    ]  # fmt: skip
    pd.DataFrame(leie, columns=cols).to_csv(raw / "leie_UPDATED.csv", index=False)
    (raw / "manifest.json").write_text(json.dumps({"files": {}, "leie": {"max_excldate": "2025-03-01"}}))
    monkeypatch.setattr(q, "leie_files", lambda raw_dir: ["leie_UPDATED.csv"])

    labels = pd.DataFrame({"npi": ["1000000004", "2000000002", "1111111112"]})
    labels.to_parquet(tmp_path / "labels_raw.parquet")
    partb = pd.DataFrame(
        [
            partb_row("1000000004", 2024, "DOE", "JANE", 500.0),
            partb_row("2000000002", 2022, "ROE", "RICHARD", 400.0),
            partb_row("3000000000", 2024, "ZED", "ZOE", 100.0),  # never excluded
        ]
    )
    partb.to_parquet(tmp_path / "partb.parquet")
    return {
        "raw_dir": raw,
        "labels_raw_path": tmp_path / "labels_raw.parquet",
        "partb_path": tmp_path / "partb.parquet",
        "worksheet": tmp_path / "ws.csv",
    }


def test_sample_then_report(tmp_path, toy):
    ws = q.sample(**toy, n=2)
    assert sorted(ws["npi"]) == ["1000000004", "2000000002"]  # 1111111112 never billed Part B
    assert dict(zip(ws["npi"], ws["suggested"], strict=True)) == {"1000000004": "match", "2000000002": "check"}
    with pytest.raises(FileExistsError):
        q.sample(**toy, n=2)  # never overwrite verdicts silently

    with pytest.raises(ValueError, match="no valid verdict"):
        q.report(**toy, out=tmp_path / "r.md")

    filled = pd.read_csv(toy["worksheet"], dtype=str, keep_default_na=False)
    filled["verdict"] = ["match", "match"]
    filled.to_csv(toy["worksheet"], index=False)
    assert q.report(**toy, out=tmp_path / "r.md") is True
    text = (tmp_path / "r.md").read_text()
    assert "PASS" in text and "2/2 = 100.0%" in text
    assert "DOE" not in text and "JANE" not in text  # aggregate counts only

    filled["verdict"] = ["match", "no_match"]
    filled.to_csv(toy["worksheet"], index=False)
    assert q.report(**toy, out=tmp_path / "r.md") is False
    assert "FAIL" in (tmp_path / "r.md").read_text()
