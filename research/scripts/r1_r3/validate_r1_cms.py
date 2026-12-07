#!/usr/bin/env python3
"""Validate R1: CMS Medicare Part B (by Provider + by Provider & Service) schemas, sizes, and suppression rules."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

IN_DIR = Path(os.environ.get("R1_R3_DIR", "data/interim/r1_r3"))


def luhn_npi(npi: str) -> bool:
    if not isinstance(npi, str) or len(npi) != 10 or not npi.isdigit() or npi[0] not in ("1", "2"):
        return False
    digits = "80840" + npi
    total = 0
    for i, ch in enumerate(digits[::-1]):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def analyze_catalog(cat: dict) -> dict:
    report = {}
    for key in ("partb_provider", "partb_service", "taxonomy_crosswalk"):
        ds = cat.get(key, {})
        dists = ds.get("distributions", [])
        by_year = {}
        for d in dists:
            yr = d.get("year") or 0
            by_year.setdefault(yr, []).append(d)

        years_table = []
        prev_cols = None
        prev_yr = None
        schema_diffs = []
        for yr in sorted(by_year):
            items = by_year[yr]
            apis = [x for x in items if x.get("columns") or x.get("stats")]
            csvs = [x for x in items if (x.get("downloadURL") or "").lower().endswith((".csv", ".zip"))]
            for idx, api in enumerate(apis or [{}]):
                csv_match = csvs[idx] if idx < len(csvs) else (csvs[0] if csvs else {})
                stats = api.get("stats") or {}
                total_rows = stats.get("total_rows") or stats.get("found_rows")
                cols = api.get("columns") or []
                head = csv_match.get("head") or {}
                clen = None
                if "content-range" in head and "/" in head["content-range"]:
                    clen = head["content-range"].split("/")[-1]
                if not clen:
                    clen = head.get("content-length")
                csv_mb = round(int(clen) / (1024 * 1024), 1) if clen and str(clen).isdigit() else None
                years_table.append(
                    {
                        "year": yr,
                        "api_uuid": api.get("uuid"),
                        "title": api.get("title") or csv_match.get("title"),
                        "modified": api.get("modified") or csv_match.get("modified"),
                        "rows": total_rows,
                        "n_cols": len(cols),
                        "csv_mb": csv_mb,
                        "csv_url": csv_match.get("downloadURL"),
                        "n_api_dists_for_year": len(apis),
                    }
                )
                if cols and idx == 0:
                    if prev_cols is not None and cols != prev_cols:
                        added = [c for c in cols if c not in prev_cols]
                        removed = [c for c in prev_cols if c not in cols]
                        reordered_only = (set(cols) == set(prev_cols)) and (cols != prev_cols)
                        schema_diffs.append(
                            {
                                "from_year": prev_yr,
                                "to_year": yr,
                                "added": added,
                                "removed": removed,
                                "reordered_only": reordered_only,
                            }
                        )
                    prev_cols = cols
                    prev_yr = yr
        report[key] = {
            "title": (ds.get("entries") or [{}])[0].get("title", key),
            "modified": (ds.get("entries") or [{}])[-1].get("modified"),
            "license": (ds.get("entries") or [{}])[0].get("license"),
            "years_table": years_table,
            "schema_diffs": schema_diffs,
            "latest_columns": prev_cols or [],
        }
    return report


def analyze_samples() -> dict:
    out = {}
    for p in sorted(IN_DIR.glob("sample_partb_*.json")):
        rows = json.loads(p.read_text())
        df = pd.DataFrame(rows)
        name = p.stem.replace("sample_", "")
        info = {"n_rows": len(df), "n_cols": len(df.columns)}

        if "Rndrng_NPI" in df.columns:
            npis = df["Rndrng_NPI"].astype(str)
            info["unique_npis"] = int(npis.nunique())
            info["luhn_pass_rate"] = round(float(npis.map(luhn_npi).mean()), 6)
            bad_luhn = npis[~npis.map(luhn_npi)].unique().tolist()[:5]
            info["bad_luhn_examples"] = bad_luhn

        if {"Rndrng_NPI", "HCPCS_Cd", "Place_Of_Srvc"}.issubset(df.columns):
            dup = df.duplicated(["Rndrng_NPI", "HCPCS_Cd", "Place_Of_Srvc"]).sum()
            info["dup_npi_hcpcs_pos"] = int(dup)

        # Numeric checks & suppression checks
        for bcol in ("Tot_Benes", "Tot_Srvcs", "Tot_Sbmtd_Chrg", "Tot_Mdcr_Alowd_Amt", "Tot_Mdcr_Pymt_Amt", "Tot_Mdcr_Stdzd_Amt"):
            if bcol in df.columns:
                s = pd.to_numeric(df[bcol], errors="coerce")
                info[f"{bcol}_null_pct"] = round(float(s.isna().mean() * 100), 2)
                info[f"{bcol}_min"] = float(s.min()) if s.notna().any() else None
                info[f"{bcol}_median"] = float(s.median()) if s.notna().any() else None
                info[f"{bcol}_max"] = float(s.max()) if s.notna().any() else None

        # Check suppression indicators in by-Provider
        for scol in ("Drug_Sprsn_Ind", "Med_Sprsn_Ind"):
            if scol in df.columns:
                vc = df[scol].fillna("").astype(str).value_counts().to_dict()
                info[scol] = vc

        # Blank / suppressed rates across all columns
        blank_pct = {}
        for col in df.columns:
            is_blank = df[col].isna() | (df[col].astype(str).str.strip() == "")
            pct = round(float(is_blank.mean() * 100), 2)
            if pct > 0:
                blank_pct[col] = pct
        info["columns_with_blanks_pct"] = blank_pct

        # Entity code & specialty counts
        if "Rndrng_Prvdr_Ent_Cd" in df.columns:
            info["entity_code_counts"] = df["Rndrng_Prvdr_Ent_Cd"].value_counts(dropna=False).to_dict()
        if "Rndrng_Prvdr_Type" in df.columns:
            info["n_unique_specialties_in_sample"] = int(df["Rndrng_Prvdr_Type"].nunique())
            info["top10_specialties"] = df["Rndrng_Prvdr_Type"].value_counts().head(10).to_dict()

        # Verify payment ordering invariants
        if {"Tot_Sbmtd_Chrg", "Tot_Mdcr_Alowd_Amt", "Tot_Mdcr_Pymt_Amt"}.issubset(df.columns):
            chrg = pd.to_numeric(df["Tot_Sbmtd_Chrg"], errors="coerce")
            alow = pd.to_numeric(df["Tot_Mdcr_Alowd_Amt"], errors="coerce")
            pymt = pd.to_numeric(df["Tot_Mdcr_Pymt_Amt"], errors="coerce")
            info["chrg_lt_alow_count"] = int((chrg + 1e-6 < alow).sum())
            info["alow_lt_pymt_count"] = int((alow + 1e-6 < pymt).sum())
            info["negative_pymt_count"] = int((pymt < 0).sum())

        if {"Tot_Benes", "Tot_Srvcs"}.issubset(df.columns):
            benes = pd.to_numeric(df["Tot_Benes"], errors="coerce")
            srvcs = pd.to_numeric(df["Tot_Srvcs"], errors="coerce")
            info["benes_lt_11_count"] = int((benes < 11).sum())
            info["srvcs_lt_benes_count"] = int((srvcs + 1e-6 < benes).sum())

        out[name] = info
    return out


def main() -> None:
    cat = json.loads((IN_DIR / "cms_catalog_summary.json").read_text())
    cat_rep = analyze_catalog(cat)
    samp_rep = analyze_samples()
    full = {"catalog": cat_rep, "samples": samp_rep}
    out_path = IN_DIR / "r1_validation_report.json"
    out_path.write_text(json.dumps(full, indent=2))

    print("=== R1 CMS PART B VALIDATION SUMMARY ===")
    for k in ("partb_provider", "partb_service"):
        print(f"\n--- {cat_rep[k]['title']} ---")
        df_y = pd.DataFrame(cat_rep[k]["years_table"])
        print(df_y[["year", "api_uuid", "modified", "rows", "n_cols", "csv_mb", "n_api_dists_for_year"]].to_string(index=False))
        print("Schema changes across years:", json.dumps(cat_rep[k]["schema_diffs"], indent=2))
        print(f"Latest column count: {len(cat_rep[k]['latest_columns'])}")

    print("\n--- Sample Validation Checks ---")
    for name, inf in samp_rep.items():
        print(f"\n[{name}] rows={inf['n_rows']}, cols={inf['n_cols']}, unique_npis={inf.get('unique_npis')}, luhn={inf.get('luhn_pass_rate')}")
        print(f"  Tot_Benes min={inf.get('Tot_Benes_min')}, benes<11={inf.get('benes_lt_11_count')}, neg_pymt={inf.get('negative_pymt_count')}")
        if "Drug_Sprsn_Ind" in inf:
            print(f"  Drug_Sprsn_Ind={inf['Drug_Sprsn_Ind']}, Med_Sprsn_Ind={inf.get('Med_Sprsn_Ind')}")


if __name__ == "__main__":
    main()
