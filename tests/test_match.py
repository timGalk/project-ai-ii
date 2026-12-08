"""Toy-data tests for src.data.match (no real LEIE data, no names)."""

import hashlib
import json

import pandas as pd
import pytest

from src.data import match

HEADER = ["LASTNAME", "NPI", "EXCLTYPE", "EXCLDATE", "REINDATE"]


def leie(*rows):
    return pd.DataFrame([dict(zip(HEADER, r, strict=True)) for r in rows], dtype=str)


def test_luhn_npi():
    assert match.luhn_npi("1234567893")  # CMS's published example
    assert match.luhn_npi("1000000004") and match.luhn_npi("2000000002")
    for bad in ("1234567890", "0000000000", "3000000000", "123456789", "", "12345678a3"):
        assert not match.luhn_npi(bad), bad


def test_events_keep_valid_npis_and_normalise():
    raw = leie(
        ("A", " 1234567893 ", " 1128Aa ", "20250115", "0"),
        ("B", "0000000000", "1128a1", "20250115", "0"),  # placeholder NPI
        ("C", "", "1128a1", "20250115", "0"),  # no NPI
        ("D", "1234567890", "1128a1", "20250115", "0"),  # bad check digit
        ("E", "1000000004", "BRCH   CIA", "20240301", "20260110"),
    )
    out = match.events_from_leie(raw, "leie_rein/2601rein.csv")
    assert list(out.columns) == list(match.COLUMNS)
    assert out["npi"].tolist() == ["1234567893", "1000000004"]
    assert out["excl_type"].tolist() == ["1128aa", "brch cia"]
    assert out["excl_date"].tolist() == [pd.Timestamp("2025-01-15"), pd.Timestamp("2024-03-01")]
    assert pd.isna(out.loc[0, "rein_date"]) and out.loc[1, "rein_date"] == pd.Timestamp("2026-01-10")
    assert set(out["match_method"]) == {"npi"} and set(out["source_file"]) == {"leie_rein/2601rein.csv"}
    assert out["npi"].dtype == "string"


def test_bad_or_missing_dates_raise():
    with pytest.raises(ValueError, match="unparseable EXCLDATE"):
        match.events_from_leie(leie(("A", "1234567893", "1128a1", "2025-01-15", "0")), "x")
    with pytest.raises(ValueError, match="without EXCLDATE"):
        match.events_from_leie(leie(("A", "1234567893", "1128a1", "0", "0")), "x")


def test_match_counts_by_year():
    labels = pd.concat(
        [
            match.events_from_leie(
                leie(
                    ("A", "1234567893", "1128a1", "20230510", "0"),
                    ("B", "1000000004", "1128b4", "20230601", "0"),
                    ("C", "1111111112", "1128a1", "20050101", "0"),
                ),
                match.SNAPSHOT_NAME,
            ),
            match.events_from_leie(leie(("D", "2000000002", "1128b7", "20231001", "20250301")), "leie_rein/2503rein.csv"),
        ],
        ignore_index=True,
    )
    partb = pd.DataFrame({"Rndrng_NPI": ["1234567893", "1000000004", "1234567893"], "year": [2022, 2022, 2024]})
    c = match.match_counts(labels, partb)
    r = c.loc["2023"]
    assert (r["events"], r["npis"], r["from_snapshot"], r["from_rein"], r["primary_events"]) == (3, 3, 2, 1, 2)
    assert (r["npis_bill_CY2022"], r["primary_npis_bill_CY2022"], r["npis_bill_CY2024"]) == (2, 1, 1)
    assert c.loc["≤2007", "events"] == 1
    assert c.loc["total", "events"] == 4 and c.loc["total", "npis"] == 4


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    (raw / "leie_rein").mkdir(parents=True)
    leie(("A", "1234567893", "1128a1", "20250115", "0"), ("B", "", "1128b4", "20250115", "0")).to_csv(
        raw / match.SNAPSHOT_NAME, index=False
    )
    months = [f"25{m:02d}" for m in range(1, 13)] + [f"26{m:02d}" for m in range(1, 11)]
    supplements = [f"leie_rein/{month}rein.csv" for month in months]
    for name in supplements:
        pd.DataFrame(columns=HEADER).to_csv(raw / name, index=False)
    leie(("C", "1000000004", "1128b7", "20240301", "20250210")).to_csv(
        raw / "leie_rein/2502rein.csv", index=False
    )
    files = {
        name: {"sha256": hashlib.sha256((raw / name).read_bytes()).hexdigest()}
        for name in (match.SNAPSHOT_NAME, *supplements)
    }
    files[match.SNAPSHOT_NAME].update(fetched_at="2026-12-08T00:00:00Z")
    manifest = {"files": files, "leie": {"rows": 2, "max_excldate": "2025-01-15"}}
    (raw / "manifest.json").write_text(json.dumps(manifest))
    return raw


def test_run_end_to_end(tmp_path, raw_dir):
    partb = tmp_path / "partb.parquet"
    pd.DataFrame({"Rndrng_NPI": pd.array(["1234567893"], dtype="string"), "year": [2024]}).to_parquet(partb)
    out, report = tmp_path / "labels_raw.parquet", tmp_path / "reports" / "d3.md"
    match.run(raw_dir, out, partb, report)

    labels = pd.read_parquet(out)
    assert labels["source_file"].tolist() == [match.SNAPSHOT_NAME, "leie_rein/2502rein.csv"]
    text = report.read_text()
    assert "| 2025 | 1 | 1 | 1 | 0 | 1 | 1 | 1 |" in text
    assert "| total |" in text and "max EXCLDATE 2025-01-15" in text
    assert "Reinstatement files: 22" in text
    assert "LASTNAME" not in text and "| A " not in text  # aggregate counts only


def test_run_refuses_changed_file(tmp_path, raw_dir):
    with (raw_dir / "leie_rein/2502rein.csv").open("a") as f:
        f.write("\n")
    partb = tmp_path / "p.parquet"
    pd.DataFrame({"Rndrng_NPI": ["1234567893"], "year": [2024]}).to_parquet(partb)
    with pytest.raises(ValueError, match="sha256"):
        match.run(raw_dir, tmp_path / "x.parquet", partb, tmp_path / "r.md")
    assert not (tmp_path / "x.parquet").exists()


def test_run_refuses_incomplete_reinstatement_manifest(tmp_path, raw_dir):
    manifest_path = raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["files"]["leie_rein/2603rein.csv"]
    manifest_path.write_text(json.dumps(manifest))
    partb = tmp_path / "partb.parquet"
    out, report = tmp_path / "labels_raw.parquet", tmp_path / "d3.md"
    pd.DataFrame({"Rndrng_NPI": ["1234567893"], "year": [2024]}).to_parquet(partb)

    with pytest.raises(FileNotFoundError, match=r"missing required reinstatement.*2603rein\.csv"):
        match.run(raw_dir, out, partb, report)
    assert not out.exists()
    assert not report.exists()


def test_run_needs_partb_for_counts(tmp_path, raw_dir):
    with pytest.raises(FileNotFoundError, match="src.data.clean"):
        match.run(raw_dir, tmp_path / "x.parquet", tmp_path / "missing.parquet", tmp_path / "r.md")
    assert not (tmp_path / "x.parquet").exists()
