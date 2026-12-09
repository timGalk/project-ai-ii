"""D4: data-quality gate -> ``reports/data_quality.md``.

Two steps, because the match check is done by a person:

1. ``python -m src.data.quality sample`` draws 50 random NPI matches (D3 NPIs that
   bill Part B in a D2 year, fixed seed) and writes a **private worksheet**,
   ``data/interim/d4/match_check.csv`` (git-ignored: it ties names to exclusions).
   Each row puts the LEIE name/state/specialty next to the CMS ones, with a
   ``suggested`` verdict. Fill the ``verdict`` column by hand with ``match``,
   ``no_match`` or ``unsure`` (and an optional ``note``).
2. ``python -m src.data.quality report`` reads the filled worksheet and writes the
   report: match precision (``match`` / all 50; ``unsure`` counts as not
   confirmed) with an exact 95% CI, the >= 95% gate, an automatic name check
   on *every* matched NPI, and feature coverage (% of providers and % of
   payments with all model features). The report has aggregate counts only.
   Exit code 1 if the gate fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import beta

from src.data.clean import OUT_PATH as PARTB_PATH
from src.data.download import MANIFEST_NAME, RAW_DIR
from src.data.match import OUT_PATH as LABELS_RAW_PATH
from src.data.match import leie_files
from src.features.build import FEATURES, build_features
from src.model.peer_z import MODEL_FEATURES, transform_features

WORKSHEET_PATH = Path("data/interim/d4/match_check.csv")
REPORT_PATH = Path("reports/data_quality.md")
SAMPLE_SIZE = 50
SEED = 0
GATE = 0.95
VERDICTS = ("match", "no_match", "unsure")
LEGAL_SUFFIXES = {"LLC", "INC", "CORP", "CORPORATION", "CO", "PC", "PA", "PLLC", "LTD", "LLP", "THE"}


def norm_name(s: object) -> str:
    """Upper-case letters/digits/spaces only (``O'Brien-Smith`` -> ``OBRIENSMITH``)."""
    return re.sub(r"[^A-Z0-9 ]", "", str(s or "").upper()).strip()


def org_tokens(s: object) -> set[str]:
    return {t for t in norm_name(s).split() if t not in LEGAL_SUFFIXES}


def suggest(row: pd.Series) -> str:
    """Automatic first opinion; a person makes the final call in ``verdict``.

    ``match`` = same last name and compatible first name (equal, or one is a prefix
    of the other, e.g. a nickname), or for organisations at least half of the name
    words shared. Otherwise ``check``. State is shown but not required: people move.
    """
    if norm_name(row["leie_last"]):
        last_ok = norm_name(row["leie_last"]).replace(" ", "") == norm_name(row["cms_last_org"]).replace(" ", "")
        a, b = norm_name(row["leie_first"]), norm_name(row["cms_first"])
        first_ok = bool(a and b) and (a.startswith(b) or b.startswith(a))
        return "match" if last_ok and first_ok else "check"
    a, b = org_tokens(row["leie_busname"]), org_tokens(row["cms_last_org"])
    return "match" if a and b and len(a & b) / min(len(a), len(b)) >= 0.5 else "check"


def leie_rows(raw_dir: Path) -> pd.DataFrame:
    """All rows of the LEIE snapshot + reinstatement files that have an NPI (latest event per NPI)."""
    parts = []
    for name in leie_files(raw_dir):
        raw = pd.read_csv(raw_dir / name, dtype=str, keep_default_na=False)
        raw["NPI"] = raw["NPI"].str.strip()
        parts.append(raw[raw["NPI"].str.fullmatch(r"\d{10}") & (raw["NPI"] != "0000000000")])
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values("EXCLDATE").drop_duplicates("NPI", keep="last").set_index("NPI")


def matched_pairs(raw_dir: Path, labels_raw: pd.DataFrame, partb: pd.DataFrame) -> pd.DataFrame:
    """One row per matched NPI: LEIE identity (latest event) next to CMS identity (latest year)."""
    cms = partb.sort_values("year").drop_duplicates("Rndrng_NPI", keep="last").set_index("Rndrng_NPI")
    npis = sorted(set(labels_raw["npi"].astype(str)) & set(cms.index))
    leie = leie_rows(raw_dir).reindex(npis)
    cms = cms.reindex(npis)
    out = pd.DataFrame(
        {
            "npi": npis,
            "leie_last": leie["LASTNAME"].to_numpy(),
            "leie_first": leie["FIRSTNAME"].to_numpy(),
            "leie_busname": leie["BUSNAME"].to_numpy(),
            "cms_last_org": cms["Rndrng_Prvdr_Last_Org_Name"].to_numpy(),
            "cms_first": cms["Rndrng_Prvdr_First_Name"].to_numpy(),
            "leie_state": leie["STATE"].to_numpy(),
            "cms_state": cms["Rndrng_Prvdr_State_Abrvtn"].to_numpy(),
            "leie_city": leie["CITY"].to_numpy(),
            "cms_city": cms["Rndrng_Prvdr_City"].to_numpy(),
            "leie_specialty": (leie["GENERAL"] + " / " + leie["SPECIALTY"]).to_numpy(),
            "cms_specialty": cms["Rndrng_Prvdr_Type"].to_numpy(),
            "cms_year": cms["year"].to_numpy(),
            "excl_date": leie["EXCLDATE"].to_numpy(),
            "excl_type": leie["EXCLTYPE"].to_numpy(),
        }
    ).fillna("")
    out["suggested"] = out.apply(suggest, axis=1)
    out["same_state"] = out["leie_state"].map(norm_name) == out["cms_state"].map(norm_name)
    return out


def load_inputs(raw_dir: Path, labels_raw_path: Path, partb_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    for p, step in ((labels_raw_path, "src.data.match (D3)"), (partb_path, "src.data.clean (D2)")):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run `python -m {step}` first")
    if not (raw_dir / MANIFEST_NAME).exists():
        raise FileNotFoundError(f"{raw_dir / MANIFEST_NAME} not found; run `python -m src.data.download` first")
    return pd.read_parquet(labels_raw_path), pd.read_parquet(partb_path)


def sample(
    raw_dir: Path = RAW_DIR,
    labels_raw_path: Path = LABELS_RAW_PATH,
    partb_path: Path = PARTB_PATH,
    worksheet: Path = WORKSHEET_PATH,
    n: int = SAMPLE_SIZE,
    seed: int = SEED,
    force: bool = False,
) -> pd.DataFrame:
    if worksheet.exists() and not force:
        raise FileExistsError(f"{worksheet} exists (it may hold your verdicts); pass --force to redraw")
    labels_raw, partb = load_inputs(raw_dir, labels_raw_path, partb_path)
    pairs = matched_pairs(raw_dir, labels_raw, partb)
    if len(pairs) < n:
        raise ValueError(f"only {len(pairs)} matched NPIs, cannot sample {n}")
    ws = pairs.sample(n=n, random_state=seed).sort_values("npi").assign(verdict="", note="")
    ws = ws.drop(columns="same_state")
    worksheet.parent.mkdir(parents=True, exist_ok=True)
    ws.to_csv(worksheet, index=False)
    counts = ws["suggested"].value_counts().to_dict()
    print(f"[done] {worksheet}: {n} of {len(pairs):,} matched NPIs (seed {seed}); suggested {counts}")
    print("       Fill the `verdict` column (match / no_match / unsure), then run `python -m src.data.quality report`.")
    return ws


def read_verdicts(worksheet: Path) -> pd.DataFrame:
    if not worksheet.exists():
        raise FileNotFoundError(f"{worksheet} not found; run `python -m src.data.quality sample` first")
    # Excel in many European locales saves CSV with ";" (and CRLF); accept both.
    with worksheet.open(encoding="utf-8-sig") as f:
        sep = ";" if f.readline().count(";") > 0 else ","
    ws = pd.read_csv(worksheet, dtype=str, keep_default_na=False, sep=sep, encoding="utf-8-sig")
    if "verdict" not in ws.columns or "npi" not in ws.columns:
        raise ValueError(f"{worksheet} lost its header (columns: {list(ws.columns)[:5]}...); re-save it as CSV")
    if not ws["npi"].str.fullmatch(r"\d{10}").all():
        raise ValueError(f"{worksheet}: some NPIs are no longer 10 digits (a spreadsheet may have reformatted them)")
    ws["verdict"] = ws["verdict"].str.strip().str.lower()
    bad = ws[~ws["verdict"].isin(VERDICTS)]
    if len(bad):
        raise ValueError(
            f"{len(bad)} rows in {worksheet} have no valid verdict (use {', '.join(VERDICTS)}); "
            f"first: npi {bad['npi'].iloc[0]} = {bad['verdict'].iloc[0]!r}"
        )
    return ws


def exact_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval for a proportion k/n."""
    a = (1 - level) / 2
    lo = beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def coverage(partb: pd.DataFrame) -> pd.DataFrame:
    """Per year: % of providers and % of Medicare payment with every model feature usable."""
    feats = build_features(partb)
    usable = transform_features(feats).notna()  # what the model sees (log: non-positive -> missing)
    rows = []
    for year, idx in feats.groupby("year").groups.items():
        pay = feats.loc[idx, "Tot_Mdcr_Pymt_Amt"]
        all_ok = usable.loc[idx].all(axis=1)
        row = {
            "year": int(year),
            "providers": len(idx),
            "pct_providers_all_model_features": 100 * all_ok.mean(),
            "pct_payment_all_model_features": 100 * pay[all_ok].sum() / pay.sum(),
        }
        for f in FEATURES:
            row[f"pct_has_{f}"] = 100 * feats.loc[idx, f].notna().mean()
        rows.append(row)
    return pd.DataFrame(rows)


def report(
    raw_dir: Path = RAW_DIR,
    labels_raw_path: Path = LABELS_RAW_PATH,
    partb_path: Path = PARTB_PATH,
    worksheet: Path = WORKSHEET_PATH,
    out: Path = REPORT_PATH,
) -> bool:
    ws = read_verdicts(worksheet)
    labels_raw, partb = load_inputs(raw_dir, labels_raw_path, partb_path)
    pairs = matched_pairs(raw_dir, labels_raw, partb)
    if not set(ws["npi"]) <= set(pairs["npi"]):
        raise ValueError(f"{worksheet} has NPIs that are no longer matches; redraw with `sample --force`")

    n = len(ws)
    counts = {v: int((ws["verdict"] == v).sum()) for v in VERDICTS}
    precision = counts["match"] / n
    lo, hi = exact_ci(counts["match"], n)
    passed = precision >= GATE
    agree = pd.crosstab(ws["suggested"], ws["verdict"])
    cov = coverage(partb)
    manifest = json.loads((raw_dir / MANIFEST_NAME).read_text())

    lines = [
        "# D4: Data-quality gate",
        "",
        "Generated by `python -m src.data.quality report`; do not edit by hand. Aggregate counts only: the",
        "hand-check worksheet with names stays in git-ignored `data/interim/d4/`.",
        "",
        (f"**Gate (match precision >= {GATE:.0%}): {'PASS' if passed else 'FAIL'}**: "
        f"{counts['match']}/{n} = {precision:.1%} (exact 95% CI {lo:.1%} to {hi:.1%})."),
        "",
        "## 1. NPI match precision (hand-checked)",
        "",
        (f"- Population: {len(pairs):,} NPIs that are in D3 (`labels_raw.parquet`) **and** bill Part B in a D2 year "
        f"({', '.join(f'CY{y}' for y in sorted(partb['year'].unique()))})."),
        (f"- Sample: {n} NPIs drawn at random (seed {SEED}). For each, the LEIE record (latest exclusion event) was "
        "compared by hand with the CMS record (latest year): name, state, city and specialty."),
        "- Precision = `match` / all checked; `unsure` counts as not confirmed.",
        "",
        "| Verdict | NPIs |",
        "|---|---:|",
        *[f"| {v} | {counts[v]} |" for v in VERDICTS],
        "",
        "Automatic suggestion vs hand verdict:",
        "",
        "| suggested \\ verdict | " + " | ".join(agree.columns) + " |",
        "|---|" + "---:|" * len(agree.columns),
        *[f"| {i} | " + " | ".join(str(int(v)) for v in r) + " |" for i, r in agree.iterrows()],
        "",
        "## 2. Automatic name check on every matched NPI",
        "",
        (f"- Same last name and compatible first name (or shared organisation name): "
        f"{(pairs['suggested'] == 'match').sum():,} of {len(pairs):,} "
        f"({(pairs['suggested'] == 'match').mean():.1%}). The rest need a look (name changes, typos), "
        "they are not necessarily wrong."),
        (f"- Same state in LEIE and CMS: {pairs['same_state'].sum():,} of {len(pairs):,} "
        f"({pairs['same_state'].mean():.1%}). Providers move, so this is context, not a rule."),
        "",
        "## 3. Feature coverage",
        "",
        (f"\"All model features\" = the {len(MODEL_FEATURES)} features M4 scores "
        f"({', '.join(f'`{f}`' for f in MODEL_FEATURES)}), after M4's log transform (non-positive -> missing). "
        "Missing features score 0 in M4, so lower coverage means weaker scores, not dropped providers."),
        "",
        "| Year | Providers | % providers with all model features | % of Medicare payment |",
        "|---|---:|---:|---:|",
        *[
            f"| CY{r.year} | {r.providers:,} | {r.pct_providers_all_model_features:.2f}% | "
            f"{r.pct_payment_all_model_features:.2f}% |"
            for r in cov.itertuples()
        ],
        "",
        "Per feature (% of providers with a value, before the log transform):",
        "",
        "| Feature | " + " | ".join(f"CY{y}" for y in cov["year"]) + " |",
        "|---|" + "---:|" * len(cov),
        *[
            f"| `{f}`{'' if f in MODEL_FEATURES else ' (not in model)'} | "
            + " | ".join(f"{v:.2f}%" for v in cov[f"pct_has_{f}"])
            + " |"
            for f in FEATURES
        ],
        "",
        "## Inputs",
        "",
        (f"- LEIE snapshot max EXCLDATE {manifest['leie']['max_excldate']}, "
        f"{sum(k.startswith('leie_rein/') for k in manifest['files'])} reinstatement files (D1 manifest)."),
        f"- D2 `partb.parquet`: {len(partb):,} provider-years. D3 `labels_raw.parquet`: {len(labels_raw):,} events.",
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"[done] {out}: precision {precision:.1%} ({counts['match']}/{n}) -> {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw the 50 matches into the private worksheet")
    s.add_argument("--force", action="store_true", help="redraw even if the worksheet exists (loses verdicts)")
    sub.add_parser("report", help="read the filled worksheet and write reports/data_quality.md")
    a = p.parse_args()
    if a.cmd == "sample":
        sample(force=a.force)
    elif not report():
        sys.exit(1)


if __name__ == "__main__":
    main()
