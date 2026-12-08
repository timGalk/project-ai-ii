"""D2: clean the D1 Part B *by Provider* CSVs into ``data/processed/partb.parquet``.

One row per ``(Rndrng_NPI, year)`` with the 33 *by Provider* columns from
research/data.md (original CMS names, which M3/M4 and the baselines use), plus:

* ``year`` (int) - the calendar year of the CMS file.
* ``drug_suppressed`` (bool) - CMS blanked the drug/medical split for this row
  (``Drug_Sprsn_Ind`` is ``*`` or ``#``). The blanked ``Drug_*`` / ``Med_*``
  values stay NaN; they are never imputed as 0.

Types: ``Rndrng_NPI`` and every text/code column (incl. State FIPS, ZIP5, RUCA)
are pandas ``string``, stripped and upper-cased (older CMS files are ALL CAPS,
newer ones Title Case), with blanks as NA. Counts and amounts are float64.

The raw files are taken from ``data/raw/manifest.json`` and their sha256 is
checked first. The output is validated before it is written: unique
``(Rndrng_NPI, year)``, 10-digit NPIs, ``Tot_Benes >= 11``, no nulls in ``Tot_*``.

Run from the repo root::

    python -m src.data.clean
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.download import MANIFEST_NAME, PARTB_PROVIDER_UUIDS, RAW_DIR, sha256_file

OUT_PATH = Path("data/processed/partb.parquet")
NPI_COL = "Rndrng_NPI"
YEAR_COL = "year"
SUPPRESSED_COL = "drug_suppressed"
MIN_BENES = 11  # CMS drops providers with < 11 beneficiaries

TEXT_COLS = (
    NPI_COL,
    "Rndrng_Prvdr_Last_Org_Name",
    "Rndrng_Prvdr_First_Name",
    "Rndrng_Prvdr_MI",
    "Rndrng_Prvdr_Crdntls",
    "Rndrng_Prvdr_Ent_Cd",
    "Rndrng_Prvdr_St1",
    "Rndrng_Prvdr_City",
    "Rndrng_Prvdr_State_Abrvtn",
    "Rndrng_Prvdr_State_FIPS",
    "Rndrng_Prvdr_Zip5",
    "Rndrng_Prvdr_Cntry",
    "Rndrng_Prvdr_RUCA",
    "Rndrng_Prvdr_Type",
    "Rndrng_Prvdr_Mdcr_Prtcptg_Ind",
    "Drug_Sprsn_Ind",
    "Med_Sprsn_Ind",
)
NUMERIC_COLS = (
    "Tot_HCPCS_Cds",
    "Tot_Benes",
    "Tot_Srvcs",
    "Tot_Sbmtd_Chrg",
    "Tot_Mdcr_Alowd_Amt",
    "Tot_Mdcr_Pymt_Amt",
    "Tot_Mdcr_Stdzd_Amt",
    "Drug_Tot_HCPCS_Cds",
    "Drug_Tot_Benes",
    "Drug_Tot_Srvcs",
    "Drug_Mdcr_Pymt_Amt",
    "Med_Tot_Benes",
    "Med_Mdcr_Pymt_Amt",
    "Bene_Avg_Age",
    "Bene_Avg_Risk_Scre",
    "Bene_Dual_Cnt",
)
#: The 33 *by Provider* columns kept from the raw CSV (output keeps the CMS file order).
KEEP_COLS = (*TEXT_COLS, *NUMERIC_COLS)
TOT_COLS = tuple(c for c in NUMERIC_COLS if c.startswith("Tot_"))
#: Columns CMS blanks when the drug/medical split is suppressed.
SPLIT_COLS = tuple(c for c in NUMERIC_COLS if c.startswith(("Drug_", "Med_")))


def clean_year(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """Clean one CMS *by Provider* year (raw columns read as strings)."""
    missing = [c for c in KEEP_COLS if c not in raw.columns]
    if missing:
        raise KeyError(f"CY{year} file is missing columns: {missing}")

    out = pd.DataFrame(index=raw.index)
    for col in [c for c in raw.columns if c in KEEP_COLS]:
        s = raw[col].astype("string").str.strip()
        if col in NUMERIC_COLS:
            # Blank -> NaN; anything else non-numeric is an error, not silently NaN.
            out[col] = pd.to_numeric(s.mask(s == ""), errors="raise").astype("float64")
        else:
            out[col] = s.str.upper().mask(s == "")
    out.insert(1, YEAR_COL, year)
    out[SUPPRESSED_COL] = out["Drug_Sprsn_Ind"].notna().astype(bool)
    return out.reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` listing every D2 rule the table breaks."""
    problems = []
    dup = int(df.duplicated([NPI_COL, YEAR_COL]).sum())
    if dup:
        problems.append(f"{dup} duplicate ({NPI_COL}, {YEAR_COL}) rows")
    bad_npi = int((~df[NPI_COL].str.fullmatch(r"\d{10}").fillna(False)).sum())
    if bad_npi:
        problems.append(f"{bad_npi} NPIs that are not 10 digits")
    low = int((df["Tot_Benes"] < MIN_BENES).sum())
    if low:
        problems.append(f"{low} rows with Tot_Benes < {MIN_BENES}")
    nulls = {c: int(n) for c in TOT_COLS if (n := df[c].isna().sum())}
    if nulls:
        problems.append(f"nulls in Tot_* columns: {nulls}")
    # Suppressed rows must keep NaN (never 0); unsuppressed rows must have the split.
    sup = df[SUPPRESSED_COL]
    filled = {c: int(n) for c in SPLIT_COLS if (n := df.loc[sup, c].notna().sum())}
    if filled:
        problems.append(f"values present in suppressed rows: {filled}")
    gaps = {c: int(n) for c in SPLIT_COLS if (n := df.loc[~sup, c].isna().sum())}
    if gaps:
        problems.append(f"blanks in unsuppressed rows: {gaps}")
    if problems:
        raise ValueError("partb failed D2 checks: " + "; ".join(problems))


def raw_partb_files(raw_dir: Path, verify: bool = True) -> dict[int, Path]:
    """Map year -> raw CSV path from the D1 manifest, checking each file's sha256."""
    manifest_path = raw_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found; run `python -m src.data.download` first")
    files = json.loads(manifest_path.read_text())["files"]
    out = {}
    for year in PARTB_PROVIDER_UUIDS:
        name = f"partb_provider_{year}.csv"
        if name not in files:
            raise FileNotFoundError(f"{name} is not in {manifest_path}; re-run the download")
        path = raw_dir / name
        if verify and sha256_file(path) != files[name]["sha256"]:
            raise ValueError(f"{path} does not match the sha256 in {manifest_path}; re-run the download")
        out[year] = path
    return out


def run(raw_dir: Path = RAW_DIR, out_path: Path = OUT_PATH, verify: bool = True) -> pd.DataFrame:
    parts = []
    for year, path in raw_partb_files(raw_dir, verify).items():
        print(f"[read] CY{year} {path}")
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=list(KEEP_COLS))
        parts.append(clean_year(raw, year))
    df = pd.concat(parts, ignore_index=True)
    validate(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    for year, g in df.groupby(YEAR_COL):
        print(
            f"[ok  ] CY{year}: {len(g):,} providers, {g['Rndrng_Prvdr_Type'].nunique()} specialties, "
            f"drug_suppressed {g[SUPPRESSED_COL].mean():.1%}, Tot_Mdcr_Pymt_Amt ${g['Tot_Mdcr_Pymt_Amt'].sum() / 1e9:,.1f}B"
        )
    print(f"[done] {out_path} ({len(df):,} rows x {df.shape[1]} cols, {out_path.stat().st_size / 1e6:,.0f} MB)")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--no-verify", action="store_true", help="skip the sha256 check of the raw CSVs")
    args = p.parse_args()
    run(args.raw_dir, args.out, verify=not args.no_verify)


if __name__ == "__main__":
    main()
