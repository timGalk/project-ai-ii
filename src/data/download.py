"""D1: download the raw inputs into ``data/raw/`` and write ``data/raw/manifest.json``.

Files (PLAN §7, research/data.md):

* CMS Part B *by Provider* bulk CSVs for CY2022 (train) and CY2024 (test), ~0.95 GB total.
  The CSV URLs are looked up in ``data.cms.gov/data.json`` from the pinned Data API
  UUIDs, because CMS moves the files to new folders when it republishes them.
* OIG LEIE ``UPDATED.csv``. OIG replaces it every month, so the label cutoff
  (2026-10-20) is applied later in E2, not here. ``--leie-file`` uses a local copy
  instead (e.g. Nazarii's 2026-10-20 snapshot).
* LEIE monthly reinstatement supplements ``2501rein.csv`` .. ``2610rein.csv``.

The manifest records url, sha256, size and fetch time for each file, plus the LEIE
row count and ``max(EXCLDATE)``, so later steps can tell which release they used.

Run from the repo root::

    python -m src.data.download                 # skip files already listed in the manifest
    python -m src.data.download --force         # re-download everything
    python -m src.data.download --leie-file PATH
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

RAW_DIR = Path("data/raw")
MANIFEST_NAME = "manifest.json"
USER_AGENT = "Mozilla/5.0 (compatible; research-data-download/1.0)"
CHUNK = 1 << 20

CMS_CATALOG_URL = "https://data.cms.gov/data.json"
#: Data API UUIDs of "Medicare Physician & Other Practitioners - by Provider" (research/data_cms.md).
PARTB_PROVIDER_UUIDS = {
    2022: "21555c17-ec1b-4e74-b2c6-925c6cbb3147",
    2024: "8889d81e-2ee7-448f-8713-f071038289b5",
}
PARTB_REQUIRED_COLS = ("Rndrng_NPI", "Rndrng_Prvdr_Type", "Tot_Benes", "Tot_Mdcr_Pymt_Amt", "Tot_Mdcr_Stdzd_Amt")

LEIE_URL = "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv"
LEIE_REQUIRED_COLS = ("NPI", "EXCLTYPE", "EXCLDATE", "REINDATE")
REIN_FIRST, REIN_LAST = "2501", "2610"


def partb_csv_url(catalog: dict, uuid: str) -> str:
    """Return the bulk CSV ``downloadURL`` of the data.json release whose API distribution is ``uuid``."""
    for ds in catalog.get("dataset", []):
        dists = ds.get("distribution", [])
        if any(uuid in (d.get("accessURL") or "") for d in dists):
            csvs = [d["downloadURL"] for d in dists if (d.get("downloadURL") or "").lower().endswith(".csv")]
            if len(csvs) != 1:
                raise RuntimeError(f"Expected 1 CSV for CMS dataset {uuid}, found {len(csvs)}: {csvs}")
            return csvs[0]
    raise RuntimeError(f"CMS dataset {uuid} not found in {CMS_CATALOG_URL}")


def rein_supplement_urls(first: str = REIN_FIRST, last: str = REIN_LAST) -> list[str]:
    """URLs of the monthly reinstatement files ``YYMMrein.csv`` from ``first`` to ``last`` (inclusive)."""
    yy, mm = int(first[:2]), int(first[2:])
    urls = []
    while f"{yy:02d}{mm:02d}" <= last:
        urls.append(f"https://oig.hhs.gov/exclusions/downloadables/20{yy:02d}/{yy:02d}{mm:02d}rein.csv")
        yy, mm = (yy + 1, 1) if mm == 12 else (yy, mm + 1)
    return urls


def csv_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        return next(csv.reader(f), [])


def check_columns(path: Path, required: tuple[str, ...]) -> None:
    missing = [c for c in required if c not in csv_header(path)]
    if missing:
        raise RuntimeError(f"{path} is missing expected columns {missing}; wrong or changed file?")


def leie_summary(path: Path) -> dict:
    """Row count and latest exclusion date of an LEIE CSV (``EXCLDATE`` is YYYYMMDD, ``0`` = none)."""
    rows, max_date = 0, ""
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            d = (row.get("EXCLDATE") or "").strip()
            if len(d) == 8 and d.isdigit() and d > max_date:
                max_date = d
    if not max_date:
        raise RuntimeError(f"No valid EXCLDATE in {path}")
    return {"rows": rows, "max_excldate": f"{max_date[:4]}-{max_date[4:6]}-{max_date[6:]}"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def download(url: str, dest: Path, retries: int = 3, timeout: int = 120) -> dict:
    """Stream ``url`` to ``dest`` (via a ``.part`` file) and return its manifest entry."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            h = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while chunk := resp.read(CHUNK):
                    out.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
            if size == 0:
                raise RuntimeError("empty response")
            os.replace(tmp, dest)
            return {"url": url, "sha256": h.hexdigest(), "bytes": size, "fetched_at": now_utc()}
        except Exception as exc:  # any failure is retried, then re-raised
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"Download failed after {retries} attempts: {url}: {exc}") from exc
            print(f"  retry {attempt}/{retries - 1} for {url}: {exc}")
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def load_manifest(raw_dir: Path) -> dict:
    path = raw_dir / MANIFEST_NAME
    return json.loads(path.read_text()) if path.exists() else {"files": {}}


def save_manifest(raw_dir: Path, manifest: dict) -> None:
    manifest["updated_at"] = now_utc()
    (raw_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def is_current(raw_dir: Path, manifest: dict, name: str) -> bool:
    """True if ``name`` is in the manifest and the file on disk still has the recorded size."""
    entry = manifest["files"].get(name)
    path = raw_dir / name
    return bool(entry) and path.exists() and path.stat().st_size == entry["bytes"]


def fetch(
    raw_dir: Path, manifest: dict, name: str, url: str, force: bool, required: tuple[str, ...], **extra: object
) -> None:
    if not force and is_current(raw_dir, manifest, name):
        print(f"[skip] {name} (in manifest)")
        return
    print(f"[get ] {name} <- {url}")
    entry = download(url, raw_dir / name)
    check_columns(raw_dir / name, required)
    manifest["files"][name] = {**entry, **extra}
    save_manifest(raw_dir, manifest)  # save after each file so an interrupted run keeps its progress
    print(f"       {entry['bytes'] / 1e6:,.1f} MB  sha256={entry['sha256'][:12]}...")


def run(raw_dir: Path = RAW_DIR, force: bool = False, leie_file: Path | None = None) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(raw_dir)
    manifest.setdefault("files", {})

    # CMS Part B by Provider (bulk CSV, not the API).
    partb_names = {year: f"partb_provider_{year}.csv" for year in PARTB_PROVIDER_UUIDS}
    if force or not all(is_current(raw_dir, manifest, n) for n in partb_names.values()):
        # Kept in the manifest too, as the record of which catalog the CSV URLs came from.
        print(f"[get ] cms_data.json <- {CMS_CATALOG_URL}")
        manifest["files"]["cms_data.json"] = download(CMS_CATALOG_URL, raw_dir / "cms_data.json", timeout=300)
        save_manifest(raw_dir, manifest)
        catalog = json.loads((raw_dir / "cms_data.json").read_text())
        for year, uuid in PARTB_PROVIDER_UUIDS.items():
            url = partb_csv_url(catalog, uuid)
            fetch(raw_dir, manifest, partb_names[year], url, force, PARTB_REQUIRED_COLS, cms_dataset_uuid=uuid, year=year)
    else:
        print("[skip] Part B CSVs (in manifest)")

    # LEIE snapshot: OIG download or a local copy.
    leie_name = "leie_UPDATED.csv"
    if leie_file is not None:
        dest = raw_dir / leie_name
        if leie_file.resolve() != dest.resolve():
            shutil.copyfile(leie_file, dest)
        check_columns(dest, LEIE_REQUIRED_COLS)
        manifest["files"][leie_name] = {
            "url": f"local copy ({leie_file.name})",
            "sha256": sha256_file(dest),
            "bytes": dest.stat().st_size,
            "fetched_at": now_utc(),
        }
    else:
        fetch(raw_dir, manifest, leie_name, LEIE_URL, force, LEIE_REQUIRED_COLS)
    manifest["leie"] = {"file": leie_name, **leie_summary(raw_dir / leie_name)}

    # LEIE reinstatement supplements.
    for url in rein_supplement_urls():
        fetch(raw_dir, manifest, f"leie_rein/{url.rsplit('/', 1)[-1]}", url, force, LEIE_REQUIRED_COLS)

    save_manifest(raw_dir, manifest)
    print(f"[done] {len(manifest['files'])} files; LEIE max(EXCLDATE) = {manifest['leie']['max_excldate']}")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--force", action="store_true", help="re-download files already in the manifest")
    p.add_argument("--leie-file", type=Path, help="use this local LEIE CSV instead of downloading UPDATED.csv")
    args = p.parse_args()
    run(args.raw_dir, args.force, args.leie_file)


if __name__ == "__main__":
    main()
