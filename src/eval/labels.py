"""Build E2 provider-year labels from the D2 and D3 Parquet outputs.

Run `python -m src.eval.labels` from the repository root to write the four
configured splits and an aggregate base-rate summary to `data/processed`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

PROCESSED = Path("data/processed")
CONFIG_PATH = Path("eval_config.json")
LABEL_CUTOFF = pd.Timestamp("2026-10-20")
PARTB_COLUMNS = ["Rndrng_NPI", "year"]
EVENT_COLUMNS = ["npi", "excl_date", "excl_type", "match_method"]

# The 22 codes observed in R4 include categories outside both positive sets.
KNOWN_EXCLUSION_CODES = frozenset({
    "1128a1", "1128a2", "1128a3", "1128a4", "1128aa",
    "1128b1", "1128b2", "1128b3", "1128b4", "1128b5", "1128b6", "1128b7",
    "1128b8", "1128b11", "1128b12", "1128b14", "1128b15", "1128b16",
    "1156", "1160", "brch sa", "brch cia",
})


def build_split(
    partb: pd.DataFrame,
    labels_raw: pd.DataFrame,
    feature_year: int,
    label_start: str | date,
    label_end: str | date,
    codes: Collection[str],
) -> pd.DataFrame:
    """Return one `npi, feature_year, y` row per eligible provider in the year.

    An earlier exclusion removes the provider from the cohort regardless of
    category or reinstatement. An eligible provider is positive if any selected
    exclusion falls in the inclusive window. Reinstatement records can supply
    those events. Zero denotes an unlabelled provider.
    """
    start = pd.Timestamp(label_start)
    end = pd.Timestamp(label_end)
    if pd.isna(start) or pd.isna(end) or start.tz is not None or end.tz is not None:
        raise ValueError("the label window needs two dates without a timezone")
    start = start.normalize()
    end = min(end.normalize(), LABEL_CUTOFF)
    if start.year <= feature_year or start > end:
        raise ValueError("the label window must follow the feature year and end by the cutoff")

    if not codes or isinstance(codes, str) or set(codes) - KNOWN_EXCLUSION_CODES:
        raise ValueError("codes must contain known exclusion types in normalised form")

    npi = partb.loc[partb["year"].eq(feature_year), "Rndrng_NPI"].astype("string")
    if npi.empty:
        raise ValueError(f"partb has no providers for CY{feature_year}")
    if npi.duplicated().any():
        raise ValueError(f"partb contains duplicate provider-year rows for CY{feature_year}")
    if not npi.str.fullmatch(r"[0-9]{10}").fillna(False).all() or npi.eq("0000000000").any():
        raise ValueError("partb contains a missing or invalid NPI")

    if not labels_raw["match_method"].eq("npi").fillna(False).all():
        raise ValueError("labels_raw must contain NPI-only matches")
    event_npi = labels_raw["npi"].astype("string")
    if not event_npi.str.fullmatch(r"[12][0-9]{9}").fillna(False).all():
        raise ValueError("labels_raw contains a missing or invalid NPI")
    dates = pd.to_datetime(labels_raw["excl_date"], format="ISO8601", errors="coerce")
    if dates.isna().any() or dates.dt.tz is not None:
        raise ValueError("labels_raw.excl_date must contain valid dates without a timezone")
    dates = dates.dt.normalize()
    types = labels_raw["excl_type"].astype("string").str.strip().str.replace(
        r"\s+", " ", regex=True,
    ).str.lower()
    unknown = types[~types.isin(KNOWN_EXCLUSION_CODES)].fillna("<missing>").unique()
    if len(unknown):
        raise ValueError(f"labels_raw contains unknown exclusion types: {', '.join(sorted(unknown))}")

    npi = npi[~npi.isin(event_npi[dates < start])].reset_index(drop=True)
    positives = event_npi[dates.between(start, end) & types.isin(codes)]
    return pd.DataFrame({
        "npi": npi,
        "feature_year": feature_year,
        "y": npi.isin(positives).astype("int8"),
    })


def write_splits(
    partb_path: Path = PROCESSED / "partb.parquet",
    labels_path: Path = PROCESSED / "labels_raw.parquet",
    config_path: Path = CONFIG_PATH,
    out_dir: Path = PROCESSED,
) -> pd.DataFrame:
    """Write all configured train/test variants and return their cohort summary."""
    config = json.loads(config_path.read_text())
    if pd.Timestamp(config["label_cutoff"]) != LABEL_CUTOFF:
        raise ValueError("eval config does not match the project's frozen label cutoff")
    partb = pd.read_parquet(partb_path, columns=PARTB_COLUMNS)
    events = pd.read_parquet(labels_path, columns=EVENT_COLUMNS)
    rows = []

    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir, prefix=".e2-") as temp_dir:
        staging = Path(temp_dir)
        for split, window in config["splits"].items():
            billing_providers = int(partb["year"].eq(window["feature_year"]).sum())
            for label_set, codes in config["label_sets"].items():
                labels = build_split(partb, events, **window, codes=codes)
                labels.to_parquet(staging / f"labels_{split}_{label_set}.parquet", index=False)
                positives = int(labels["y"].sum())
                rows.append({
                    "split": split,
                    "label_set": label_set,
                    "feature_year": window["feature_year"],
                    "eligible_providers": len(labels),
                    "prior_exclusions_removed": billing_providers - len(labels),
                    "positives": positives,
                    "base_rate": positives / len(labels) if len(labels) else float("nan"),
                })
        summary = pd.DataFrame(rows)
        summary_path = out_dir / "labels_summary.csv"
        staged_summary = staging / summary_path.name
        summary.to_csv(staged_summary, index=False)
        # Publish the summary last so its presence marks a complete run.
        summary_path.unlink(missing_ok=True)
        for path in sorted(staging.glob("*.parquet")):
            path.replace(out_dir / path.name)
        staged_summary.replace(summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--partb", type=Path, default=PROCESSED / "partb.parquet")
    parser.add_argument("--labels-raw", type=Path, default=PROCESSED / "labels_raw.parquet")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED)
    args = parser.parse_args()
    summary = write_splits(args.partb, args.labels_raw, args.config, args.out_dir)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
