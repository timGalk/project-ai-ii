"""M3 features: per-unit billing ratios per provider-year from CMS Part B *by Provider*.

Input is D2's ``data/processed/partb.parquet`` (one row per ``(Rndrng_NPI, year)``,
original CMS column names). Output keeps the identity / peer-group columns and adds
one column per feature in :data:`FEATURES`.

Design rules (PLAN §7, research/evaluation_methods.md):

* **Per-unit only, no volume.** Raw totals (payments, services, beneficiaries)
  are left out of the features, so the score is not "expensive = risky". The
  totals are passed through as context columns for the baselines and for
  evaluation (recall by payment share, small-practice share).
* **No imputation.** A ratio with a missing, zero or negative denominator is
  NaN. Suppressed drug/medical splits (``*`` / ``#``) come through as blanks in
  CMS and stay NaN; they are never read as 0.
* Features are raw ratios. Any transform (e.g. log) belongs to the model, so
  the table stays readable in explanations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NPI_COL = "Rndrng_NPI"
YEAR_COL = "year"
SPECIALTY_COL = "Rndrng_Prvdr_Type"
ENTITY_COL = "Rndrng_Prvdr_Ent_Cd"

#: Identity / peer-group columns copied to the output unchanged.
ID_COLS = (NPI_COL, YEAR_COL, SPECIALTY_COL, ENTITY_COL)

#: Totals copied to the output as context (never used as model features).
CONTEXT_COLS = ("Tot_Benes", "Tot_Srvcs", "Tot_Mdcr_Pymt_Amt")

FEATURES = (
    "srvcs_per_bene",
    "stdzd_pymt_per_bene",
    "stdzd_pymt_per_srvc",
    "markup",
    "drug_pymt_share",
    "risk_adj_pymt_per_bene",
)
"""Model features, all per-unit (see module docstring)."""

FEATURE_DESCRIPTIONS = {
    "srvcs_per_bene": "services per beneficiary",
    "stdzd_pymt_per_bene": "standardised Medicare payment per beneficiary",
    "stdzd_pymt_per_srvc": "standardised Medicare payment per service",
    "markup": "submitted charges / Medicare allowed amount",
    "drug_pymt_share": "share of Medicare payment for Part B drugs",
    "risk_adj_pymt_per_bene": "standardised payment per beneficiary / average HCC risk score",
}

_NUMERIC_INPUTS = (
    "Tot_Benes",
    "Tot_Srvcs",
    "Tot_Sbmtd_Chrg",
    "Tot_Mdcr_Alowd_Amt",
    "Tot_Mdcr_Pymt_Amt",
    "Tot_Mdcr_Stdzd_Amt",
    "Drug_Mdcr_Pymt_Amt",
    "Bene_Avg_Risk_Scre",
)
REQUIRED_COLS = (*ID_COLS, *_NUMERIC_INPUTS)


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """``num / den``, NaN where the denominator is missing, zero or negative."""
    return (num / den.where(den > 0)).astype("float64")


def build_features(partb: pd.DataFrame) -> pd.DataFrame:
    """Return one row per ``(Rndrng_NPI, year)`` with ID, context and feature columns.

    Raises ``KeyError`` if a required column is missing and ``ValueError`` on
    missing NPIs or duplicate ``(Rndrng_NPI, year)`` rows. The input is not mutated.
    """
    missing = [c for c in REQUIRED_COLS if c not in partb.columns]
    if missing:
        raise KeyError(f"partb is missing columns: {missing}")

    npi = partb[NPI_COL].astype("string").str.strip()
    if npi.isna().any() or (npi == "").any():
        raise ValueError(f"{NPI_COL} has missing/empty values")
    year = pd.to_numeric(partb[YEAR_COL], errors="raise").astype("int64")
    dup = pd.DataFrame({"npi": npi, "year": year}).duplicated()
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate ({NPI_COL}, {YEAR_COL}) rows; expected one row per provider-year")

    benes = _num(partb, "Tot_Benes")
    srvcs = _num(partb, "Tot_Srvcs")
    stdzd = _num(partb, "Tot_Mdcr_Stdzd_Amt")

    out = pd.DataFrame(
        {
            NPI_COL: npi.to_numpy(),
            YEAR_COL: year.to_numpy(),
            SPECIALTY_COL: partb[SPECIALTY_COL].astype("string").str.strip().to_numpy(),
            ENTITY_COL: partb[ENTITY_COL].astype("string").str.strip().to_numpy(),
        }
    )
    for col in CONTEXT_COLS:
        out[col] = _num(partb, col).to_numpy()

    per_bene = _ratio(stdzd, benes)
    feats = {
        "srvcs_per_bene": _ratio(srvcs, benes),
        "stdzd_pymt_per_bene": per_bene,
        "stdzd_pymt_per_srvc": _ratio(stdzd, srvcs),
        "markup": _ratio(_num(partb, "Tot_Sbmtd_Chrg"), _num(partb, "Tot_Mdcr_Alowd_Amt")),
        "drug_pymt_share": _ratio(_num(partb, "Drug_Mdcr_Pymt_Amt"), _num(partb, "Tot_Mdcr_Pymt_Amt")),
        "risk_adj_pymt_per_bene": _ratio(per_bene, _num(partb, "Bene_Avg_Risk_Scre")),
    }
    for name in FEATURES:
        values = feats[name].to_numpy()
        out[name] = np.where(np.isfinite(values), values, np.nan)
    return out


__all__ = [
    "CONTEXT_COLS",
    "ENTITY_COL",
    "FEATURES",
    "FEATURE_DESCRIPTIONS",
    "ID_COLS",
    "NPI_COL",
    "REQUIRED_COLS",
    "SPECIALTY_COL",
    "YEAR_COL",
    "build_features",
]
