"""Offline tests for src.data.download: file:// URLs stand in for CMS and OIG."""

import hashlib
import json

import pytest

from src.data import download as dl

PARTB_HEADER = "Rndrng_NPI,Rndrng_Prvdr_Type,Tot_Benes,Tot_Mdcr_Pymt_Amt,Tot_Mdcr_Stdzd_Amt\n"
LEIE_HEADER = "LASTNAME,FIRSTNAME,NPI,EXCLTYPE,EXCLDATE,REINDATE\n"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_rein_supplement_urls_cross_year():
    urls = dl.rein_supplement_urls("2511", "2602")
    assert [u.rsplit("/", 1)[-1] for u in urls] == ["2511rein.csv", "2512rein.csv", "2601rein.csv", "2602rein.csv"]
    assert urls[0] == "https://oig.hhs.gov/exclusions/downloadables/2025/2511rein.csv"
    assert urls[-1] == "https://oig.hhs.gov/exclusions/downloadables/2026/2602rein.csv"
    assert len(dl.rein_supplement_urls()) == 22  # 2501..2610


def test_partb_csv_url_picks_csv_of_matching_release():
    catalog = {
        "dataset": [
            {"distribution": [{"accessURL": "https://x/dataset/other-uuid/data"}, {"downloadURL": "https://x/other.csv"}]},
            {
                "distribution": [
                    {"downloadURL": "https://x/MUP_PHY_D24_Prov.csv"},
                    {"accessURL": "https://x/dataset/abc-uuid/data"},
                ]
            },
        ]
    }
    assert dl.partb_csv_url(catalog, "abc-uuid") == "https://x/MUP_PHY_D24_Prov.csv"
    with pytest.raises(RuntimeError, match="not found"):
        dl.partb_csv_url(catalog, "missing-uuid")


def test_leie_summary_ignores_zero_dates(tmp_path):
    p = write(tmp_path / "leie.csv", LEIE_HEADER + "A,B,0000000000,1128a1,20261020,0\nC,D,,1128b4,0,0\nE,F,,1128a1,19990101,0\n")
    assert dl.leie_summary(p) == {"rows": 3, "max_excldate": "2026-10-20"}


def test_check_columns_rejects_wrong_file(tmp_path):
    p = write(tmp_path / "x.csv", "<html>not a csv</html>\n")
    with pytest.raises(RuntimeError, match="missing expected columns"):
        dl.check_columns(p, dl.LEIE_REQUIRED_COLS)


def test_download_hashes_and_leaves_no_part_file(tmp_path):
    src = write(tmp_path / "src.csv", "a,b\n1,2\n")
    entry = dl.download(src.as_uri(), tmp_path / "out" / "f.csv")
    assert entry["sha256"] == hashlib.sha256(b"a,b\n1,2\n").hexdigest()
    assert entry["bytes"] == 8
    assert not list((tmp_path / "out").glob("*.part"))


@pytest.fixture
def fake_sources(tmp_path, monkeypatch):
    srv = tmp_path / "srv"
    p22 = write(srv / "p22.csv", PARTB_HEADER + "1000000004,Dermatology,11,100,90\n")
    p24 = write(srv / "p24.csv", PARTB_HEADER + "2000000002,Cardiology,20,200,180\n")
    leie = write(srv / "UPDATED.csv", LEIE_HEADER + "A,B,1000000004,1128a1,20261119,0\n")
    rein = [write(srv / f"{m}rein.csv", LEIE_HEADER + "C,D,,1128b4,20200101,20250115\n") for m in ("2501", "2502")]
    catalog = {
        "dataset": [
            {"distribution": [{"accessURL": f"https://x/dataset/{dl.PARTB_PROVIDER_UUIDS[y]}/data"}, {"downloadURL": p.as_uri()}]}
            for y, p in ((2022, p22), (2024, p24))
        ]
    }
    cat = write(srv / "data.json", json.dumps(catalog))
    monkeypatch.setattr(dl, "CMS_CATALOG_URL", cat.as_uri())
    monkeypatch.setattr(dl, "LEIE_URL", leie.as_uri())
    monkeypatch.setattr(dl, "rein_supplement_urls", lambda: [p.as_uri() for p in rein])
    return srv


def test_run_writes_manifest_and_skips_on_rerun(tmp_path, fake_sources, monkeypatch):
    raw = tmp_path / "raw"
    m = dl.run(raw)
    assert set(m["files"]) == {
        "cms_data.json",
        "partb_provider_2022.csv",
        "partb_provider_2024.csv",
        "leie_UPDATED.csv",
        "leie_rein/2501rein.csv",
        "leie_rein/2502rein.csv",
    }
    for name, e in m["files"].items():
        assert e["sha256"] == hashlib.sha256((raw / name).read_bytes()).hexdigest()
        assert e["bytes"] == (raw / name).stat().st_size
        assert e["url"] and e["fetched_at"]
    assert m["files"]["partb_provider_2024.csv"]["cms_dataset_uuid"] == dl.PARTB_PROVIDER_UUIDS[2024]
    assert m["leie"] == {"file": "leie_UPDATED.csv", "rows": 1, "max_excldate": "2026-11-19"}
    assert json.loads((raw / "manifest.json").read_text())["files"] == m["files"]

    # Second run must not download again (OIG rotates UPDATED.csv; the pinned copy stays).
    def no_download(*a, **k):
        raise AssertionError("re-downloaded a file that is already in the manifest")

    monkeypatch.setattr(dl, "download", no_download)
    assert dl.run(raw)["files"] == m["files"]


def test_run_with_local_leie_copy(tmp_path, fake_sources):
    local = write(tmp_path / "leie_2026-10-20.csv", LEIE_HEADER + "A,B,1000000004,1128a1,20261020,0\n")
    m = dl.run(tmp_path / "raw", leie_file=local)
    assert m["files"]["leie_UPDATED.csv"]["url"] == "local copy (leie_2026-10-20.csv)"
    assert m["leie"]["max_excldate"] == "2026-10-20"
