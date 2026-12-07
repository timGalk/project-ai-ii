#!/usr/bin/env python3
"""Validate R2: LEIE + NPPES field lists, NPI coverage, matching precision/recall, and taxonomy crosswalk."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd

try:
    from research.scripts.r1_r3.validate_r1_cms import luhn_npi
except ModuleNotFoundError:  # run directly as a script from the repo root
    from validate_r1_cms import luhn_npi

IN_DIR = Path(os.environ.get("R1_R3_DIR", "data/interim/r1_r3"))
LEIE_PATH = Path("data/leie_snapshot.csv")

PRIMARY_FRAUD_CODES = {"1128a1", "1128a3", "1128b1", "1128b7", "1128aa"}
SENSITIVITY_CODES = PRIMARY_FRAUD_CODES | {
    "1128b2",
    "1128b3",
    "1128b5",
    "1128b6",
    "1128b8",
    "1128b15",
    "1128b16",
    "1128a4",
    "brch sa",
    "brch cia",
}


def parse_leie_date(s: pd.Series) -> pd.Series:
    """Parse LEIE YYYYMMDD date strings; LEIE writes "0" (or blank) for no date, which becomes NaT."""
    return pd.to_datetime(s.astype(str).str.strip().replace({"0": pd.NA, "": pd.NA}), format="%Y%m%d", errors="coerce")


def norm_excl_code(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def norm_text(s: object) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return re.sub(r"[^A-Z0-9 ]", "", str(s).upper()).strip()


def validate_leie() -> dict:
    df = pd.read_csv(LEIE_PATH, dtype=str, keep_default_na=False)
    n_total = len(df)
    cols = list(df.columns)

    npi_clean = df["NPI"].str.strip()
    is_10dig = npi_clean.str.fullmatch(r"\d{10}") & (npi_clean != "0000000000")
    is_luhn = npi_clean.map(luhn_npi)

    df["valid_10dig_npi"] = is_10dig
    df["valid_luhn_npi"] = is_luhn
    df["excl_code_norm"] = df["EXCLTYPE"].map(norm_excl_code)
    df["excl_year"] = df["EXCLDATE"].str[:4]
    df["is_entity"] = (df["LASTNAME"].str.strip() == "") & (df["BUSNAME"].str.strip() != "")
    df["is_individual"] = df["LASTNAME"].str.strip() != ""
    df["has_dob"] = (df["DOB"].str.strip() != "") & (df["DOB"].str.strip() != "0")
    df["has_upin"] = (df["UPIN"].str.strip() != "") & (df["UPIN"].str.strip() != "0")

    # Parse dates check (E4 gotcha)
    excl_dt = parse_leie_date(df["EXCLDATE"])
    rein_nonzero = int(((df["REINDATE"].str.strip() != "0") & (df["REINDATE"].str.strip() != "")).sum())
    waiver_nonzero = int(((df["WAIVERDATE"].str.strip() != "0") & (df["WAIVERDATE"].str.strip() != "")).sum())

    # Era breakdown (NPI enumeration launched May 2007)
    def era_bucket(y: str) -> str:
        if not y or y < "2008":
            return "1977-2007 (pre-NPI)"
        if y <= "2020":
            return "2008-2020"
        return "2021-2026 (train/test era)"

    df["era"] = df["excl_year"].map(era_bucket)
    era_stats = []
    for era_name, g in df.groupby("era"):
        g_prim = g[g["excl_code_norm"].isin(PRIMARY_FRAUD_CODES)]
        era_stats.append(
            {
                "era": era_name,
                "rows": int(len(g)),
                "valid_10dig_npi": int(g["valid_10dig_npi"].sum()),
                "pct_10dig_npi": round(float(g["valid_10dig_npi"].mean() * 100), 2),
                "valid_luhn_npi": int(g["valid_luhn_npi"].sum()),
                "primary_fraud_rows": int(len(g_prim)),
                "primary_fraud_npi": int(g_prim["valid_luhn_npi"].sum()),
                "primary_fraud_pct_npi": round(float(g_prim["valid_luhn_npi"].mean() * 100), 2) if len(g_prim) else 0.0,
            }
        )

    # Duplicate NPIs in LEIE (providers excluded multiple times)
    npi_rows = df[df["valid_10dig_npi"]]
    n_unique_npis = int(npi_rows["NPI"].str.strip().nunique())
    n_dup_npi_rows = int(len(npi_rows) - n_unique_npis)
    # No names in the report: it should not tie identifiable people to exclusions.
    bad_luhn_npis = npi_rows[~npi_rows["valid_luhn_npi"]][["NPI", "EXCLTYPE", "EXCLDATE"]].to_dict(orient="records")

    # Why rows lack NPI in 2021-2026: breakdown by GENERAL & SPECIALTY
    rec_nonpi = df[(df["excl_year"] >= "2021") & (~df["valid_10dig_npi"])]
    rec_npi = df[(df["excl_year"] >= "2021") & (df["valid_10dig_npi"])]

    # Supplements summary
    supp_dir = IN_DIR / "leie_supplements"
    excl_supps = sorted(supp_dir.glob("*excl.csv"))
    rein_supps = sorted(supp_dir.glob("*rein.csv"))
    rein_total, rein_npi = 0, 0
    if rein_supps:
        rdf = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in rein_supps], ignore_index=True)
        rein_total = len(rdf)
        rein_npi = int(rdf["NPI"].str.strip().map(luhn_npi).sum())

    return {
        "total_rows": n_total,
        "columns": cols,
        "min_excldate": str(excl_dt.min().date()) if excl_dt.notna().any() else None,
        "max_excldate": str(excl_dt.max().date()) if excl_dt.notna().any() else None,
        "unparseable_excldate": int(excl_dt.isna().sum()),
        "reindate_nonzero": rein_nonzero,
        "waiverdate_nonzero": waiver_nonzero,
        "valid_10dig_npi_count": int(is_10dig.sum()),
        "valid_10dig_npi_pct": round(float(is_10dig.mean() * 100), 2),
        "valid_luhn_npi_count": int(is_luhn.sum()),
        "valid_luhn_npi_pct": round(float(is_luhn.mean() * 100), 2),
        "bad_luhn_examples": bad_luhn_npis[:10],
        "unique_valid_npis": n_unique_npis,
        "duplicate_npi_rows": n_dup_npi_rows,
        "entity_rows": int(df["is_entity"].sum()),
        "entity_with_npi": int(df.loc[df["is_entity"], "valid_luhn_npi"].sum()),
        "individual_rows": int(df["is_individual"].sum()),
        "individual_with_npi": int(df.loc[df["is_individual"], "valid_luhn_npi"].sum()),
        "dob_present_pct_individuals": round(float(df.loc[df["is_individual"], "has_dob"].mean() * 100), 2),
        "upin_present_pct": round(float(df["has_upin"].mean() * 100), 2),
        "era_breakdown": era_stats,
        "recent_2021_2026_nonpi_top_specialties": rec_nonpi["SPECIALTY"].value_counts().head(15).to_dict(),
        "recent_2021_2026_nonpi_top_general": rec_nonpi["GENERAL"].value_counts().head(10).to_dict(),
        "recent_2021_2026_withnpi_top_specialties": rec_npi["SPECIALTY"].value_counts().head(15).to_dict(),
        "supplements": {
            "excl_files_count": len(excl_supps),
            "rein_files_count": len(rein_supps),
            "first_supp": excl_supps[0].name if excl_supps else None,
            "last_supp": excl_supps[-1].name if excl_supps else None,
            "rein_rows_total": rein_total,
            "rein_rows_valid_npi": rein_npi,
        },
    }


def validate_nppes_and_matching() -> dict:
    zips = json.loads((IN_DIR / "nppes_zips_meta.json").read_text())
    bench = json.loads((IN_DIR / "matching_benchmark.json").read_text())

    # Evaluate Ground Truth Individuals (hold out NPI, test matching tiers!)
    gt_ind = bench["gt_ind"]
    cms_2022 = bench["cms_presence"].get("2022", {})
    cms_2024 = bench["cms_presence"].get("2024", {})

    tiers = {
        "T1_exact_last_first_mi_zip5": {"tp": 0, "fp": 0, "ambig": 0},
        "T2_exact_last_first_mi_city_state": {"tp": 0, "fp": 0, "ambig": 0},
        "T3_exact_last_first_zip5": {"tp": 0, "fp": 0, "ambig": 0},
        "T4_exact_last_first_city_state": {"tp": 0, "fp": 0, "ambig": 0},
        "T5_unique_last_first_state": {"tp": 0, "fp": 0, "ambig": 0},
    }
    nppes_has_true_npi = 0
    true_npi_state_matches_leie = 0
    true_npi_in_name_state_cands = 0
    true_npi_in_name_us_cands = 0
    deactivated_in_nppes = 0

    for item in gt_ind:
        r = item["leie"]
        true_npi = r["NPI"].strip()
        l_mi = norm_text(r.get("MIDNAME", ""))[:1]
        l_city = norm_text(r.get("CITY", ""))
        l_state = norm_text(r.get("STATE", ""))
        l_zip5 = re.sub(r"\D", "", r.get("ZIP", ""))[:5]

        by_npi = item["nppes_by_npi"]
        if by_npi:
            nppes_has_true_npi += 1
            b0 = by_npi[0]
            if b0.get("basic", {}).get("status") != "A":
                deactivated_in_nppes += 1
            addrs = b0.get("addresses", [])
            nppes_states = {norm_text(a.get("state", "")) for a in addrs}
            if l_state in nppes_states:
                true_npi_state_matches_leie += 1
        else:
            # Deactivated NPIs often disappear from NPPES search API!
            deactivated_in_nppes += 1

        cands = item["nppes_name_state"]
        if any(str(c.get("number")) == true_npi for c in cands):
            true_npi_in_name_state_cands += 1
        elif any(str(c.get("number")) == true_npi for c in item.get("nppes_name_us", [])):
            true_npi_in_name_us_cands += 1

        def filter_cands(pred) -> list[str]:
            matched = []
            for c in cands:
                basic = c.get("basic", {})
                c_mi = norm_text(basic.get("middle_name", ""))[:1]
                addrs = c.get("addresses", [])
                c_cities = {norm_text(a.get("city", "")) for a in addrs}
                c_zips = {re.sub(r"\D", "", a.get("postal_code", ""))[:5] for a in addrs}
                if pred(c_mi, c_cities, c_zips):
                    matched.append(str(c.get("number")))
            return sorted(set(matched))

        rule_defs = {
            "T1_exact_last_first_mi_zip5": lambda mi, cities, zips: bool(l_mi and mi == l_mi and l_zip5 and l_zip5 in zips),
            "T2_exact_last_first_mi_city_state": lambda mi, cities, zips: bool(l_mi and mi == l_mi and l_city and l_city in cities),
            "T3_exact_last_first_zip5": lambda mi, cities, zips: bool(l_zip5 and l_zip5 in zips and (not l_mi or not mi or mi == l_mi)),
            "T4_exact_last_first_city_state": lambda mi, cities, zips: bool(l_city and l_city in cities and (not l_mi or not mi or mi == l_mi)),
            "T5_unique_last_first_state": lambda mi, cities, zips: bool(not l_mi or not mi or mi == l_mi),
        }
        for tname, fn in rule_defs.items():
            m = filter_cands(fn)
            if len(m) == 1:
                if m[0] == true_npi:
                    tiers[tname]["tp"] += 1
                else:
                    tiers[tname]["fp"] += 1
            elif len(m) > 1:
                tiers[tname]["ambig"] += 1

    for tname, d in tiers.items():
        denom = d["tp"] + d["fp"]
        d["precision"] = round(d["tp"] / denom, 4) if denom else None
        d["recall_of_150"] = round(d["tp"] / max(len(gt_ind), 1), 4)

    # Evaluate No-NPI Primary Fraud sample (2021-2026): how many even exist in NPPES or bill CMS Part B?
    nonpi_ind = bench["nonpi_primary_ind"]
    nonpi_any_nppes = 0
    nonpi_unique_nppes = 0
    nonpi_strict_addr_match = 0
    nonpi_any_cms_2022_or_2024 = 0
    nonpi_strict_cms_2022_or_2024 = 0
    nonpi_cms_details = []

    for item in nonpi_ind:
        r = item["leie"]
        l_mi = norm_text(r.get("MIDNAME", ""))[:1]
        l_city = norm_text(r.get("CITY", ""))
        l_zip5 = re.sub(r"\D", "", r.get("ZIP", ""))[:5]
        cands = item["nppes_name_state"]
        if cands:
            nonpi_any_nppes += 1
        if len(cands) == 1:
            nonpi_unique_nppes += 1

        cand_nums = [str(c.get("number")) for c in cands if c.get("number")]
        in_cms = [n for n in cand_nums if n in cms_2022 or n in cms_2024]
        if in_cms:
            nonpi_any_cms_2022_or_2024 += 1

        # Strict match: unique candidate matching city or zip5 + compatible MI
        strict_nums = []
        for c in cands:
            basic = c.get("basic", {})
            c_mi = norm_text(basic.get("middle_name", ""))[:1]
            addrs = c.get("addresses", [])
            c_cities = {norm_text(a.get("city", "")) for a in addrs}
            c_zips = {re.sub(r"\D", "", a.get("postal_code", ""))[:5] for a in addrs}
            mi_ok = (not l_mi) or (not c_mi) or (l_mi == c_mi)
            addr_ok = (l_zip5 and l_zip5 in c_zips) or (l_city and l_city in c_cities)
            if mi_ok and addr_ok:
                strict_nums.append(str(c.get("number")))
        strict_nums = sorted(set(strict_nums))
        if len(strict_nums) == 1:
            nonpi_strict_addr_match += 1
            if strict_nums[0] in cms_2022 or strict_nums[0] in cms_2024:
                nonpi_strict_cms_2022_or_2024 += 1
                # De-identified: no names, NPIs, cities or ZIPs of either the excluded or the matched person.
                cms_rec = cms_2024.get(strict_nums[0]) or cms_2022.get(strict_nums[0]) or {}
                nonpi_cms_details.append(
                    {
                        "leie_specialty": r["SPECIALTY"],
                        "leie_state": r["STATE"],
                        "excl_year": r["EXCLDATE"][:4],
                        "excl_type": r["EXCLTYPE"],
                        "cms_prvdr_type": cms_rec.get("Rndrng_Prvdr_Type"),
                        "cms_state": cms_rec.get("Rndrng_Prvdr_State_Abrvtn"),
                        "in_cms_2022": strict_nums[0] in cms_2022,
                        "in_cms_2024": strict_nums[0] in cms_2024,
                    }
                )

    # Also check No-NPI Primary Fraud Organizations (80 sampled)
    nonpi_org = bench["nonpi_primary_org"]
    org_any_nppes = sum(1 for x in nonpi_org if x["nppes_org_state"])
    org_any_cms = 0
    for x in nonpi_org:
        nums = [str(c.get("number")) for c in x["nppes_org_state"] if c.get("number")]
        if any(n in cms_2022 or n in cms_2024 for n in nums):
            org_any_cms += 1

    # Crosswalk & taxonomy check
    xw_info = {}
    xw_path = IN_DIR / "cms_taxonomy_crosswalk.json"
    if xw_path.exists():
        xw = pd.DataFrame(json.loads(xw_path.read_text()))
        xw_info["rows"] = len(xw)
        xw_info["columns"] = list(xw.columns)
        for col in xw.columns:
            xw_info[f"unique_{col}"] = int(xw[col].nunique())

        # Compare CMS Part B 2024 Rndrng_Prvdr_Type values against Crosswalk descriptions!
        s24_path = IN_DIR / "sample_partb_provider_2024.json"
        if s24_path.exists():
            s24 = pd.DataFrame(json.loads(s24_path.read_text()))
            partb_types = set(s24["Rndrng_Prvdr_Type"].dropna().unique())
            xw_desc_col = [c for c in xw.columns if "type" in c.lower() or "desc" in c.lower()][0]
            xw_types = set(xw[xw_desc_col].dropna().unique())
            exact_overlap = partb_types & xw_types
            xw_info["partb_2024_sample_unique_types"] = len(partb_types)
            xw_info["exact_match_in_crosswalk"] = len(exact_overlap)
            xw_info["partb_types_not_exact_in_crosswalk"] = sorted(partb_types - xw_types)[:15]

    return {
        "nppes_zips": [
            {
                "url": z["url"],
                "total_mb": round(z["total_bytes"] / (1024 * 1024), 1) if z.get("total_bytes") else None,
                "entries": [
                    {
                        "filename": e["filename"],
                        "uncompressed_mb": round(e["uncompressed_bytes"] / (1024 * 1024), 1),
                        "column_count": e.get("column_count"),
                    }
                    for e in z.get("entries", [])
                ],
            }
            for z in zips
        ],
        "ground_truth_benchmark_ind": {
            "n_sampled": len(gt_ind),
            "active_in_nppes_api_by_npi": nppes_has_true_npi,
            "missing_or_deactivated_in_nppes_api": deactivated_in_nppes,
            "true_npi_state_matches_leie": true_npi_state_matches_leie,
            "true_npi_found_by_name_state_api": true_npi_in_name_state_cands,
            "true_npi_found_by_name_us_only": true_npi_in_name_us_cands,
            "tiers": tiers,
        },
        "nonpi_2021_2026_primary_fraud_ind": {
            "population_total": bench["populations"]["recent_nonpi_primary_ind"],
            "n_sampled": len(nonpi_ind),
            "any_nppes_name_state_cand": nonpi_any_nppes,
            "unique_nppes_name_state_cand": nonpi_unique_nppes,
            "strict_addr_unique_nppes_match": nonpi_strict_addr_match,
            "any_cand_bills_partb_2022_or_2024": nonpi_any_cms_2022_or_2024,
            "strict_match_bills_partb_2022_or_2024": nonpi_strict_cms_2022_or_2024,
            "strict_partb_matches_examples": nonpi_cms_details[:10],
        },
        "nonpi_2021_2026_primary_fraud_org": {
            "population_total": bench["populations"]["recent_nonpi_primary_org"],
            "n_sampled": len(nonpi_org),
            "any_nppes_org_state_cand": org_any_nppes,
            "any_cand_bills_partb_2022_or_2024": org_any_cms,
        },
        "taxonomy_crosswalk": xw_info,
    }


def main() -> None:
    leie_rep = validate_leie()
    nppes_rep = validate_nppes_and_matching()
    full = {"leie": leie_rep, "nppes_and_matching": nppes_rep}
    (IN_DIR / "r2_validation_report.json").write_text(json.dumps(full, indent=2))
    print("=== R2 LEIE + NPPES VALIDATION SUMMARY ===")
    print(json.dumps(leie_rep, indent=2))
    print("\n=== NPPES & MATCHING BENCHMARK ===")
    print(json.dumps(nppes_rep, indent=2))


if __name__ == "__main__":
    main()
