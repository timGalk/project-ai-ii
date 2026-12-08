"""D3: LEIE exclusion events with a valid NPI -> ``data/processed/labels_raw.parquet``.

Sources (from the D1 manifest, sha256 checked):

* ``leie_UPDATED.csv`` - everyone currently excluded (``REINDATE`` is always 0 here).
* ``leie_rein/YYMMrein.csv`` - people reinstated that month. They are no longer in
  ``UPDATED.csv``, so without these files reinstated providers would silently
  become negatives.

Output: one row per exclusion event with a valid NPI (10 digits, not all zeros,
Luhn check digit with the ``80840`` prefix). Nothing is deduplicated; E2 picks
events per label window. Columns:

``npi`` (string), ``excl_date``, ``rein_date`` (datetime, NaT if none),
``excl_type`` (strip, collapse spaces, lowercase: ``1128Aa`` -> ``1128aa``),
``match_method`` (``"npi"``), ``source_file`` (manifest name).

It also writes ``reports/d3_match_counts.md``: events and NPIs per exclusion
year, and how many bill Part B in each D2 year (needs ``partb.parquet``).
The report holds aggregate counts only, no names.

Run from the repo root::

    python -m src.data.match
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.clean import NPI_COL, YEAR_COL
from src.data.clean import OUT_PATH as PARTB_PATH
from src.data.download import MANIFEST_NAME, RAW_DIR, rein_supplement_urls, sha256_file

OUT_PATH = Path("data/processed/labels_raw.parquet")
REPORT_PATH = Path("reports/d3_match_counts.md")
SNAPSHOT_NAME = "leie_UPDATED.csv"
REIN_PREFIX = "leie_rein/"
COLUMNS = ("npi", "excl_date", "rein_date", "excl_type", "match_method", "source_file")
#: Primary (fraud-related) codes from PLAN §7 / research/evaluation_labels.md, only used for the report.
PRIMARY_CODES = frozenset({"1128a1", "1128a3", "1128b1", "1128b7", "1128aa"})


def luhn_npi(npi: str) -> bool:
    """NPI check digit: Luhn over ``80840`` + the 10 digits (CMS NPI standard)."""
    if len(npi) != 10 or not npi.isdigit() or npi[0] not in "12":
        return False
    total = 0
    for i, ch in enumerate(reversed("80840" + npi)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def norm_excl_type(s: pd.Series) -> pd.Series:
    """``strip`` + collapse inner whitespace + ``lower`` (research/evaluation_labels.md)."""
    return s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.lower()


def parse_leie_date(s: pd.Series, col: str, allow_missing: bool) -> pd.Series:
    """YYYYMMDD -> datetime. ``0``/blank means "no date"; anything else unparseable raises."""
    s = s.astype("string").str.strip()
    missing = s.isna() | s.isin(["", "0"])
    parsed = pd.to_datetime(s.mask(missing), format="%Y%m%d", errors="coerce")
    bad = parsed.isna() & ~missing
    if bad.any():
        raise ValueError(f"{int(bad.sum())} unparseable {col} values, e.g. {s[bad].iloc[0]!r}")
    if not allow_missing and missing.any():
        raise ValueError(f"{int(missing.sum())} rows without {col}")
    return parsed


def events_from_leie(raw: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """Exclusion events with a valid NPI from one LEIE-format CSV (all columns as strings)."""
    npi = raw["NPI"].astype("string").str.strip().fillna("")
    keep = npi.map(luhn_npi).astype(bool)
    raw, npi = raw[keep], npi[keep]
    out = pd.DataFrame(
        {
            "npi": npi.astype("string"),
            "excl_date": parse_leie_date(raw["EXCLDATE"], "EXCLDATE", allow_missing=False),
            "rein_date": parse_leie_date(raw["REINDATE"], "REINDATE", allow_missing=True),
            "excl_type": norm_excl_type(raw["EXCLTYPE"]),
            "match_method": "npi",
            "source_file": source_file,
        }
    )
    out[["match_method", "source_file"]] = out[["match_method", "source_file"]].astype("string")
    return out.reset_index(drop=True)


def leie_files(raw_dir: Path, verify: bool = True) -> list[str]:
    """Verify the manifest contains the snapshot and every planned reinstatement file."""
    manifest_path = raw_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found; run `python -m src.data.download` first")
    files = json.loads(manifest_path.read_text())["files"]
    if SNAPSHOT_NAME not in files:
        raise FileNotFoundError(f"{SNAPSHOT_NAME} is not in {manifest_path}; re-run the download")
    required = {f"{REIN_PREFIX}{url.rsplit('/', 1)[-1]}" for url in rein_supplement_urls()}
    missing = required.difference(files)
    if missing:
        raise FileNotFoundError(
            f"{manifest_path} is missing required reinstatement files: "
            f"{', '.join(sorted(missing))}; re-run the download"
        )
    names = [SNAPSHOT_NAME, *sorted(n for n in files if n.startswith(REIN_PREFIX))]
    for name in names:
        if verify and sha256_file(raw_dir / name) != files[name]["sha256"]:
            raise ValueError(f"{raw_dir / name} does not match the sha256 in {manifest_path}; re-run the download")
    return names


def build_labels_raw(raw_dir: Path = RAW_DIR, verify: bool = True) -> pd.DataFrame:
    parts = []
    for name in leie_files(raw_dir, verify):
        raw = pd.read_csv(raw_dir / name, dtype=str, keep_default_na=False)
        parts.append(events_from_leie(raw, name))
    return pd.concat(parts, ignore_index=True)[list(COLUMNS)]


def match_counts(labels: pd.DataFrame, partb: pd.DataFrame) -> pd.DataFrame:
    """Per exclusion year: events, NPIs, source split, and NPIs billing Part B in each D2 year."""
    df = labels.assign(excl_year=labels["excl_date"].dt.year, rein=labels["source_file"] != SNAPSHOT_NAME)
    df["excl_year"] = df["excl_year"].where(df["excl_year"] >= 2008, 2007)  # NPIs exist from 2007; few before
    df["primary"] = df["excl_type"].isin(PRIMARY_CODES)
    years = sorted(partb[YEAR_COL].unique())
    for y in years:
        df[f"bills_{y}"] = df["npi"].isin(set(partb.loc[partb[YEAR_COL] == y, NPI_COL]))

    g = df.groupby("excl_year")
    out = pd.DataFrame(
        {
            "events": g.size(),
            "npis": g["npi"].nunique(),
            "from_snapshot": g["rein"].apply(lambda s: int((~s).sum())),
            "from_rein": g["rein"].sum(),
            "primary_events": g["primary"].sum(),
        }
    )
    for y in years:
        out[f"npis_bill_CY{y}"] = df[df[f"bills_{y}"]].groupby("excl_year")["npi"].nunique()
        out[f"primary_npis_bill_CY{y}"] = df[df[f"bills_{y}"] & df["primary"]].groupby("excl_year")["npi"].nunique()
    out = out.fillna(0).astype("int64")
    out.index = out.index.map(lambda y: "≤2007" if y == 2007 else str(y))
    out.index.name = "excl_year"
    total = pd.DataFrame(
        {
            "events": [len(df)],
            "npis": [df["npi"].nunique()],
            "from_snapshot": [int((~df["rein"]).sum())],
            "from_rein": [int(df["rein"].sum())],
            "primary_events": [int(df["primary"].sum())],
            **{f"npis_bill_CY{y}": [df.loc[df[f"bills_{y}"], "npi"].nunique()] for y in years},
            **{f"primary_npis_bill_CY{y}": [df.loc[df[f"bills_{y}"] & df["primary"], "npi"].nunique()] for y in years},
        },
        index=pd.Index(["total"], name="excl_year"),
    )
    return pd.concat([out, total])


def write_report(counts: pd.DataFrame, labels: pd.DataFrame, raw_dir: Path, path: Path) -> None:
    manifest = json.loads((raw_dir / MANIFEST_NAME).read_text())
    snap = manifest["files"][SNAPSHOT_NAME]
    rein_names = sorted(n.removeprefix(REIN_PREFIX) for n in manifest["files"] if n.startswith(REIN_PREFIX))
    key = ["npi", "excl_date", "excl_type"]
    in_both = labels[labels["source_file"] != SNAPSHOT_NAME].merge(
        labels.loc[labels["source_file"] == SNAPSHOT_NAME, key].drop_duplicates(), on=key
    )
    cols = counts.columns
    header = "| excl_year | " + " | ".join(cols) + " |\n|---|" + "---:|" * len(cols) + "\n"
    rows = "".join(f"| {i} | " + " | ".join(f"{v:,}" for v in r) + " |\n" for i, r in counts.iterrows())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# D3: LEIE NPI match counts by exclusion year\n\n"
        "Generated by `python -m src.data.match`; do not edit by hand. Aggregate counts only.\n\n"
        f"- LEIE snapshot: `{SNAPSHOT_NAME}`, {manifest['leie']['rows']:,} rows, max EXCLDATE "
        f"{manifest['leie']['max_excldate']}, sha256 `{snap['sha256'][:12]}…`, fetched {snap['fetched_at']}.\n"
        f"- Reinstatement files: {len(rein_names)} (`{rein_names[0]}` … `{rein_names[-1]}`).\n"
        "- Match: exact NPI only (`match_method = \"npi\"`); valid = 10 digits + Luhn check digit.\n"
        f"- Events in a reinstatement file that are also in the snapshot (same NPI, date, type): {len(in_both):,}. "
        "Kept as-is; E2 deduplicates per window.\n"
        "- Columns: `events` = rows in `labels_raw.parquet`; `npis` = distinct NPIs; `from_rein` = events only "
        "known from reinstatement files; `primary_*` = codes "
        f"{', '.join(sorted(PRIMARY_CODES))}; `npis_bill_CYyyyy` = distinct NPIs that are in D2's Part B file "
        "for that year. These are not E2 labels: no label window, cutoff or prior-exclusion filter is applied.\n\n"
        + header
        + rows
    )


def run(
    raw_dir: Path = RAW_DIR,
    out_path: Path = OUT_PATH,
    partb_path: Path = PARTB_PATH,
    report_path: Path = REPORT_PATH,
    verify: bool = True,
) -> pd.DataFrame:
    if not partb_path.exists():
        raise FileNotFoundError(f"{partb_path} not found; run `python -m src.data.clean` (D2) for the match counts")
    labels = build_labels_raw(raw_dir, verify)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out_path, index=False)
    print(f"[done] {out_path}: {len(labels):,} events, {labels['npi'].nunique():,} NPIs")

    partb = pd.read_parquet(partb_path, columns=[NPI_COL, YEAR_COL])
    counts = match_counts(labels, partb)
    write_report(counts, labels, raw_dir, report_path)
    print(f"[done] {report_path}")
    print(counts.to_string())
    return labels


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--partb", type=Path, default=PARTB_PATH)
    p.add_argument("--report", type=Path, default=REPORT_PATH)
    p.add_argument("--no-verify", action="store_true", help="skip the sha256 check of the raw LEIE files")
    a = p.parse_args()
    run(a.raw_dir, a.out, a.partb, a.report, verify=not a.no_verify)


if __name__ == "__main__":
    main()
