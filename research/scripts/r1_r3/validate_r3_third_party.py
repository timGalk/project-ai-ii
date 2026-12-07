#!/usr/bin/env python3
"""Validate R3: Third-party sources (OpenMedicare, Kaggle dataset, GitHub reference)."""

from __future__ import annotations

import io
import json
import os
import re
import zipfile
from pathlib import Path

import pandas as pd

IN_DIR = Path(os.environ.get("R1_R3_DIR", "data/interim/r1_r3")) / "r3"


def strip_html(html: str) -> str:
    txt = re.sub(r"<script[\s\S]*?</script>", " ", html, flags=re.I)
    txt = re.sub(r"<style[\s\S]*?</style>", " ", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def audit_openmedicare() -> dict:
    info = {"pages": {}, "files": [], "samples_inspected": {}}
    for slug in ("downloads", "methodology", "about", "fraud"):
        p = IN_DIR / f"openmedicare_{slug}.html"
        if p.exists():
            txt = strip_html(p.read_text(errors="replace"))
            info["pages"][slug] = {
                "chars": len(txt),
                "mentions_cc_by": bool(re.search(r"CC[- ]BY", txt, re.I)),
                "mentions_leie": bool(re.search(r"LEIE|OIG|exclusion", txt, re.I)),
                "mentions_random_forest_or_ml": bool(re.search(r"random forest|machine learning|xgboost|trained on", txt, re.I)),
                "years_mentioned": sorted(set(re.findall(r"\b20(?:1[3-9]|2[0-6])\b", txt))),
                "excerpt": txt[:1500],
            }
    fmeta_path = IN_DIR / "openmedicare_files_meta.json"
    if fmeta_path.exists():
        info["files"] = json.loads(fmeta_path.read_text())

    for sp in sorted(IN_DIR.glob("om_sample_*")):
        raw = sp.read_bytes()
        txt = raw.decode("utf-8", errors="replace")
        sample_summary = {"bytes_fetched": len(raw), "head_preview": txt[:600]}
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                sample_summary["json_top_keys"] = list(obj.keys())[:20]
            elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
                sample_summary["json_list_len"] = len(obj)
                sample_summary["json_item_keys"] = list(obj[0].keys())
        except Exception:
            pass
        info["samples_inspected"][sp.name] = sample_summary
    return info


def audit_kaggle() -> dict:
    info = {}
    p_html = IN_DIR / "kaggle_page.html"
    if p_html.exists():
        raw_html = p_html.read_text(errors="replace")
        info["page_chars"] = len(raw_html)
        # Extract embedded JSON-LD or state snippets
        ld_matches = re.findall(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>([\s\S]*?)</script>', raw_html, flags=re.I)
        if ld_matches:
            try:
                info["json_ld"] = json.loads(ld_matches[0])
            except Exception:
                info["json_ld_raw"] = ld_matches[0][:1500]
        txt = strip_html(raw_html)
        info["page_excerpt"] = txt[:1500]

    dl_bin = IN_DIR / "kaggle_download.bin"
    if dl_bin.exists():
        b = dl_bin.read_bytes()
        info["download_bytes"] = len(b)
        if b[:4] == b"PK\x03\x04":
            z = zipfile.ZipFile(io.BytesIO(b))
            info["zip_files"] = z.namelist()
            csv_analyses = {}
            for name in z.namelist():
                if name.lower().endswith(".csv"):
                    df = pd.read_csv(z.open(name))
                    col_stats = {}
                    for c in df.columns:
                        s = df[c]
                        entry = {"dtype": str(s.dtype), "nunique": int(s.nunique()), "nulls": int(s.isna().sum())}
                        if pd.api.types.is_numeric_dtype(s):
                            entry["min"] = float(s.min())
                            entry["mean"] = round(float(s.mean()), 4)
                            entry["std"] = round(float(s.std()), 4)
                            entry["max"] = float(s.max())
                        else:
                            entry["top5"] = s.astype(str).value_counts().head(5).to_dict()
                        col_stats[c] = entry
                    csv_analyses[name] = {
                        "rows": len(df),
                        "columns": list(df.columns),
                        "has_npi_column": any("npi" in c.lower() for c in df.columns),
                        "column_stats": col_stats,
                    }
            info["csv_analyses"] = csv_analyses
        else:
            info["download_preview"] = b[:400].decode("utf-8", errors="replace")
    elif (IN_DIR / "kaggle_download_error.txt").exists():
        info["download_error"] = (IN_DIR / "kaggle_download_error.txt").read_text()
    return info


def audit_github_ref() -> dict:
    info = {}
    mp = IN_DIR / "github_ref_meta.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        info["full_name"] = m.get("full_name")
        info["license"] = m.get("license")
        info["pushed_at"] = m.get("pushed_at")
        info["description"] = m.get("description")
    rp = IN_DIR / "github_ref_readme.md"
    if rp.exists():
        txt = rp.read_text(errors="replace")
        info["readme_chars"] = len(txt)
        info["readme_head"] = txt[:1500]
    return info


def main() -> None:
    out = {
        "openmedicare": audit_openmedicare(),
        "kaggle": audit_kaggle(),
        "github_ref": audit_github_ref(),
    }
    (IN_DIR.parent / "r3_validation_report.json").write_text(json.dumps(out, indent=2))
    print("=== R3 THIRD-PARTY VALIDATION SUMMARY ===")
    print("OpenMedicare pages:", {k: {kk: vv for kk, vv in v.items() if kk != "excerpt"} for k, v in out["openmedicare"]["pages"].items()})
    print("OpenMedicare files count:", len(out["openmedicare"]["files"]))
    print("OpenMedicare samples:", list(out["openmedicare"]["samples_inspected"].keys()))
    print("Kaggle summary keys:", list(out["kaggle"].keys()))
    if "csv_analyses" in out["kaggle"]:
        for fn, ca in out["kaggle"]["csv_analyses"].items():
            print(f"  Kaggle CSV {fn}: rows={ca['rows']}, cols={ca['columns']}, has_npi={ca['has_npi_column']}")
    print("GitHub ref license:", out["github_ref"].get("license"))


if __name__ == "__main__":
    main()
