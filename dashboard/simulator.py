"""What-if simulator: score a hypothetical provider with the saved, frozen model.

Nothing is trained here. The model is the verified pickle written by
``python -m src.model.export``. Peer statistics are fitted on the CY2024 providers,
exactly as ``src.model.supervised.supervised_features`` does for the test year, and
the hypothetical provider is scored against them. ``model_matrix`` repeats the last
step of ``supervised_features`` for rows scored against fixed peer statistics;
``tests/test_simulator.py`` checks it reproduces that function exactly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.features.build import (
    ENTITY_COL,
    NPI_COL,
    SPECIALTY_COL,
    YEAR_COL,
    build_features,
)
from src.model.peer_z import MODEL_FEATURES, PeerZModel
from src.model.supervised import Z_CLIP

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"
MODEL_PATH = ROOT / "data/models/supervised_hgb_depth3.pkl"
YEAR = 2024
SIM_NPI = "0000000000"

# model feature -> plain description of what moves it (used in the explanation chart)
PLAIN = {
    "srvcs_per_bene": "Services per patient",
    "stdzd_pymt_per_bene": "Payment per patient",
    "stdzd_pymt_per_srvc": "Payment per service",
    "markup": "Charge-to-allowed ratio",
    "risk_adj_pymt_per_bene": "Risk-adjusted payment per patient",
    "Tot_Benes": "Medicare patients",
    "Tot_Srvcs": "Number of services",
    "Tot_Mdcr_Pymt_Amt": "Total Medicare payment",
    "drug_pymt_share": "Drug share of payment",
    "is_org": "Organization",
}


def plain_name(column: str) -> str:
    """Plain label for a model column; raw and peer-compared versions of a ratio are labelled apart."""
    if column.startswith("z_"):
        return f"{PLAIN[column[2:]]} (vs specialty)"
    if column.startswith("log_"):
        return PLAIN[column[4:]]
    return PLAIN[column]


@dataclass(frozen=True)
class Profile:
    """A hypothetical provider, described the way a reviewer would."""

    specialty: str
    organisation: bool
    patients: float                 # Medicare beneficiaries in the year (CMS publishes 11+)
    services_per_patient: float
    payment_per_service: float      # standardised Medicare payment per service, USD
    markup: float                   # submitted charges / Medicare allowed amount
    drug_share: float               # share of Medicare payment for Part B drugs, 0..1
    risk_score: float               # average patient HCC risk score
    # specialty-typical conversions used to rebuild CMS totals (not shown to the user)
    pay_to_std: float = 1.0         # actual payment / standardised payment
    pay_to_allowed: float = 0.8     # payment / allowed amount


def to_partb_row(p: Profile) -> pd.DataFrame:
    """The profile as a one-row CMS-style table, so ``build_features`` derives the ratios itself."""
    services = p.patients * p.services_per_patient
    standardised = services * p.payment_per_service
    payment = standardised * p.pay_to_std
    allowed = payment / p.pay_to_allowed
    return pd.DataFrame({
        NPI_COL: [SIM_NPI], YEAR_COL: [YEAR], SPECIALTY_COL: [p.specialty], ENTITY_COL: ["O" if p.organisation else "I"],
        "Tot_Benes": [p.patients], "Tot_Srvcs": [services], "Tot_Sbmtd_Chrg": [allowed * p.markup],
        "Tot_Mdcr_Alowd_Amt": [allowed], "Tot_Mdcr_Pymt_Amt": [payment], "Tot_Mdcr_Stdzd_Amt": [standardised],
        "Drug_Mdcr_Pymt_Amt": [payment * p.drug_share], "Bene_Avg_Risk_Scre": [p.risk_score],
    })


def model_matrix(feats: pd.DataFrame, peer: PeerZModel) -> pd.DataFrame:
    """Model inputs for ``feats`` rows, scored against an already fitted peer model.

    Same columns and transforms as ``supervised_features``; the only difference is
    that the peer statistics are passed in instead of fitted on ``feats``.
    """
    feats = feats.reset_index(drop=True)
    z = peer.score(feats)
    X = pd.DataFrame(index=pd.Index(feats[NPI_COL].astype("string").to_numpy(), name=NPI_COL))
    for f in MODEL_FEATURES:
        x = feats[f].to_numpy(dtype="float64")
        X[f"log_{f}"] = np.log(np.where(x > 0, x, np.nan))
        X[f"z_{f}"] = np.clip(z[f"z_{f}"].to_numpy(), -Z_CLIP, Z_CLIP)
    for col in ("Tot_Benes", "Tot_Srvcs", "Tot_Mdcr_Pymt_Amt"):
        X[f"log_{col}"] = np.log1p(feats[col].clip(lower=0).to_numpy(dtype="float64"))
    X["drug_pymt_share"] = feats["drug_pymt_share"].to_numpy(dtype="float64")
    X["is_org"] = (feats[ENTITY_COL] == "O").to_numpy(dtype="float64")
    return X


@dataclass
class Context:
    """Everything the simulator needs, loaded once."""

    model: object
    peer: PeerZModel
    sorted_scores: np.ndarray       # CY2024 model scores, ascending
    typical: pd.DataFrame           # per specialty: medians of the profile inputs + entity + count
    meta: dict
    explainer: object = None        # SHAP explainer, created on first use

    @property
    def n(self) -> int:
        return len(self.sorted_scores)


def load_context(processed: Path = PROCESSED, model_path: Path = MODEL_PATH) -> Context:
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found: run `python -m src.model.export` first")
    meta_path = model_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("sklearn") and meta["sklearn"] != sklearn.__version__:
        raise RuntimeError(f"model was saved with scikit-learn {meta['sklearn']}, this is {sklearn.__version__}")
    model = joblib.load(model_path)  # our own verified file; never load pickles from elsewhere

    partb = pd.read_parquet(processed / "partb.parquet")
    p24 = partb[partb[YEAR_COL] == YEAR]
    feats = build_features(p24).reset_index(drop=True)
    peer = PeerZModel(z_cap=None).fit(feats)  # as supervised_features does for the scored year

    scores = pd.read_parquet(processed / "scores_2024_supervised.parquet", columns=["score"])["score"].to_numpy()

    p = p24.reset_index(drop=True)
    inputs = pd.DataFrame({
        SPECIALTY_COL: feats[SPECIALTY_COL], "organisation": feats[ENTITY_COL] == "O",
        "patients": feats["Tot_Benes"], "services_per_patient": feats["srvcs_per_bene"],
        "payment_per_service": feats["stdzd_pymt_per_srvc"], "markup": feats["markup"],
        "drug_share": feats["drug_pymt_share"], "risk_score": p["Bene_Avg_Risk_Scre"],
        "pay_to_std": p["Tot_Mdcr_Pymt_Amt"] / p["Tot_Mdcr_Stdzd_Amt"].where(p["Tot_Mdcr_Stdzd_Amt"] > 0),
        "pay_to_allowed": p["Tot_Mdcr_Pymt_Amt"] / p["Tot_Mdcr_Alowd_Amt"].where(p["Tot_Mdcr_Alowd_Amt"] > 0),
    })
    g = inputs.groupby(SPECIALTY_COL)
    typical = g.median(numeric_only=True)
    typical["organisation"] = g["organisation"].mean() >= 0.5
    typical["providers"] = g.size()
    typical["drug_share"] = typical["drug_share"].fillna(0.0)
    return Context(model, peer, np.sort(scores), typical.sort_values("providers", ascending=False), meta)


def typical_profile(ctx: Context, specialty: str) -> Profile:
    t = ctx.typical.loc[specialty]
    return Profile(specialty=specialty, organisation=bool(t["organisation"]), patients=float(round(t["patients"])),
                   services_per_patient=float(t["services_per_patient"]),
                   payment_per_service=float(t["payment_per_service"]), markup=float(t["markup"]),
                   drug_share=float(t["drug_share"]), risk_score=float(t["risk_score"]),
                   pay_to_std=float(t["pay_to_std"]), pay_to_allowed=float(t["pay_to_allowed"]))


def features_for(ctx: Context, profiles: list[Profile]) -> pd.DataFrame:
    rows = pd.concat([to_partb_row(p) for p in profiles], ignore_index=True)
    rows[NPI_COL] = [f"{i:010d}" for i in range(len(rows))]  # build_features rejects duplicate keys
    return model_matrix(build_features(rows), ctx.peer)


def score(ctx: Context, profiles: list[Profile]) -> np.ndarray:
    return ctx.model.predict_proba(features_for(ctx, profiles))[:, 1]


def rank_of(ctx: Context, s: float) -> tuple[int, float]:
    """(rank among CY2024 providers, 1 = highest risk; share of providers with a lower score)."""
    below = int(np.searchsorted(ctx.sorted_scores, s, side="left"))
    return min(ctx.n - below + 1, ctx.n), below / ctx.n


def explain(ctx: Context, profile: Profile, top: int = 6) -> pd.DataFrame:
    """Largest SHAP contributions (log-odds) for one profile, with plain labels."""
    import shap  # imported lazily: only this view needs it

    if ctx.explainer is None:  # same settings as the project's SHAP report
        ctx.explainer = shap.TreeExplainer(ctx.model, model_output="raw", feature_perturbation="tree_path_dependent")
    X = features_for(ctx, [profile])
    values = ctx.explainer.shap_values(X)[0]
    out = pd.DataFrame({"column": X.columns, "contribution": values})
    out["Factor"] = out["column"].map(plain_name)
    out = out.reindex(out["contribution"].abs().sort_values(ascending=False).index).head(top)
    out["Effect"] = np.where(out["contribution"] > 0, "Raises risk", "Lowers risk")
    return out.reset_index(drop=True)


def sweep(ctx: Context, profile: Profile, field: str, values: np.ndarray) -> pd.DataFrame:
    """How the provider's rank changes as one input varies, all else fixed."""
    profiles = [replace(profile, **{field: float(v)}) for v in values]
    s = score(ctx, profiles)
    pct = np.searchsorted(ctx.sorted_scores, s, side="left") / ctx.n
    return pd.DataFrame({"value": values, "higher_than": pct})
