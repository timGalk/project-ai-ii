"""Data layer for the Streamlit dashboard (no Streamlit imports, so it is testable).

Everything here reads the pipeline's existing outputs; nothing is re-trained or
re-tuned. Rankings and the cohort are exactly those of ``src.eval.compare``,
so the numbers match ``reports/evaluation.md``. Only aggregates leave this module:
no provider-level rows are shown on the dashboard.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.baselines import NPI_COL
from src.eval.compare import MODEL, TEST_YEAR, load_rankings
from src.eval.leakage import require_passed_audit
from src.eval.metrics import (
    rank_order,
    recall_curve,
    resolve_k,
    roc_auc,
    summarize_at_k,
)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"
CONFIG = ROOT / "eval_config.json"

# ranking name -> display label; colours match reports/figures/recall_curves.png
# Plain names for a non-technical audience; the Methodology tab maps them to the methods.
SERIES = {
    MODEL: "Trained model",
    "peer_z_model": "Peer comparison",
    "total_payment": "Highest payments",
}
RANDOM = "Random review"
COLOURS = {"Trained model": "#2a78d6", "Peer comparison": "#eb6834", "Highest payments": "#1baf7a",
           RANDOM: "#898781"}

# pipeline stage (plain language, shown on the dashboard) -> file that shows it has run
ARTIFACTS = (
    ("Source data download", "data/raw/manifest.json"),
    ("Billing data cleaning", "data/processed/partb.parquet"),
    ("Exclusion list matching", "data/processed/labels_raw.parquet"),
    ("Evaluation labels", "data/processed/labels_summary.csv"),
    ("Leakage check", "reports/leakage_status.json"),
    ("Trained model scores", "data/processed/scores_2024_supervised.parquet"),
    ("Peer comparison scores", "data/processed/scores_2024.parquet"),
    ("Baseline comparison", "reports/baselines.md"),
    ("Model evaluation", "reports/evaluation.md"),
    ("Match quality check", "reports/data_quality.md"),
)


@dataclass(frozen=True)
class Cohort:
    """The E5 test cohort for one label set, with the rankings aligned to it."""

    label_set: str
    y: np.ndarray                 # 1 = excluded in the test window
    excl_date: np.ndarray         # datetime64 for positives, NaT otherwise
    rankings: dict[str, pd.Series]

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def n_pos(self) -> int:
        return int(self.y.sum())


def audit_status(processed: Path = PROCESSED) -> bool:
    """True if the leakage audit passed for the current inputs. No test numbers are shown otherwise."""
    try:
        require_passed_audit(processed)
    except SystemExit:
        return False
    return True


@dataclass(frozen=True)
class MatchQuality:
    passed: bool
    correct: int
    checked: int
    ci_low: float | None  # exact 95% CI of the match precision, in %
    ci_high: float | None


def quality_status(reports: Path = REPORTS) -> MatchQuality | None:
    """The hand-checked match precision from ``data_quality.md``, or None if the report is missing."""
    path = reports / "data_quality.md"
    if not path.exists():
        return None
    text = path.read_text()
    m = re.search(r"\*\*Gate[^*]*:\s*(PASS|FAIL)\*\*:?\s*(\d+)/(\d+)", text)
    if not m:
        return None
    ci = re.search(r"CI\s*([\d.]+)%\s*to\s*([\d.]+)%", text)
    return MatchQuality(m.group(1) == "PASS", int(m.group(2)), int(m.group(3)),
                        float(ci.group(1)) if ci else None, float(ci.group(2)) if ci else None)


def first_exclusion_dates(events: pd.DataFrame, npis: pd.Series, codes: list[str],
                          start: str, end: str) -> pd.Series:
    """Earliest qualifying exclusion date per NPI, in the label window (as E2 defines a positive)."""
    types = events["excl_type"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
    dates = pd.to_datetime(events["excl_date"]).dt.normalize()
    ok = types.isin(codes) & dates.between(pd.Timestamp(start), pd.Timestamp(end))
    first = (pd.DataFrame({"npi": events["npi"].astype("string"), "d": dates})[ok]
             .groupby("npi")["d"].min())
    return first.reindex(npis.astype("string").to_numpy())


def load_cohort(label_set: str, processed: Path = PROCESSED, config_path: Path = CONFIG) -> Cohort:
    config = json.loads(config_path.read_text())
    window = config["splits"]["test"]
    partb = pd.read_parquet(processed / "partb.parquet")
    labels = pd.read_parquet(processed / f"labels_test_{label_set}.parquet")
    cohort = (partb[partb["year"] == TEST_YEAR].assign(**{NPI_COL: lambda d: d[NPI_COL].astype("string")})
              .merge(labels.rename(columns={"npi": NPI_COL}).astype({NPI_COL: "string"}), on=NPI_COL,
                     how="inner", validate="one_to_one"))
    y = cohort["y"].to_numpy(dtype=int)
    events = pd.read_parquet(processed / "labels_raw.parquet")
    dates = first_exclusion_dates(events, cohort[NPI_COL], config["label_sets"][label_set],
                                  window["label_start"], window["label_end"]).to_numpy()
    dates = np.where(y == 1, dates, np.datetime64("NaT", "ns"))
    if np.isnat(dates[y == 1]).any():
        raise ValueError("a test positive has no qualifying exclusion date; labels and events disagree")
    all_rankings = load_rankings(processed, cohort)
    return Cohort(label_set, y, dates.astype("datetime64[ns]"), {k: all_rankings[k] for k in SERIES})


def metrics_table(c: Cohort) -> pd.DataFrame:
    """AUC and top-K numbers per ranking, computed exactly as E5 does."""
    rows = []
    for name, label in SERIES.items():
        s = c.rankings[name]
        summ = summarize_at_k(s, c.y, (0.01, 0.05), ties="pessimistic").set_index("k_label")
        rows.append({"Ranking": label, "AUC": roc_auc(s, c.y),
                     "Recall @ top 1%": summ.loc["1%", "recall"], "Recall @ top 5%": summ.loc["5%", "recall"],
                     "Caught in top 1%": int(summ.loc["1%", "tp"]), "Caught in top 5%": int(summ.loc["5%", "tp"])})
    rows.append({"Ranking": RANDOM, "AUC": 0.5, "Recall @ top 1%": 0.01, "Recall @ top 5%": 0.05,
                 "Caught in top 1%": round(0.01 * c.n_pos, 1), "Caught in top 5%": round(0.05 * c.n_pos, 1)})
    return pd.DataFrame(rows)


def curves(c: Cohort, max_share: float = 1.0, points: int = 400) -> pd.DataFrame:
    """Recall vs share of providers reviewed, long format, resampled to ``points`` x values."""
    grid = np.linspace(0, max_share, points + 1)
    out = [pd.DataFrame({"share": grid, "recall": grid, "Ranking": RANDOM})]
    for name, label in SERIES.items():
        rc = recall_curve(c.rankings[name], c.y, ties="pessimistic")
        # recall is a step function of k: take the value at the largest k with share <= x
        idx = np.searchsorted(rc["provider_share"].to_numpy(), grid, side="right") - 1
        out.append(pd.DataFrame({"share": grid, "recall": rc["recall"].to_numpy()[idx], "Ranking": label}))
    return pd.concat(out, ignore_index=True)


def flagged(c: Cohort, budget: float) -> dict[str, np.ndarray]:
    """Per ranking: a bool per provider, True if in the top ``budget`` share (pessimistic ties)."""
    k = resolve_k(budget, c.n)
    out = {}
    for name, label in SERIES.items():
        order = rank_order(c.rankings[name], c.y, ties="pessimistic")
        mask = np.zeros(c.n, dtype=bool)
        mask[order[:k]] = True
        out[label] = mask
    return out


def replay(excl_date: np.ndarray, y: np.ndarray, flags: dict[str, np.ndarray], budget: float,
           start: str, end: str) -> pd.DataFrame:
    """Month-by-month replay of the test window with the CY2024 rankings held fixed.

    For each month end: how many test positives had been excluded so far, and how
    many of those each ranking had already put in its top ``budget`` share. The
    rankings use CY2024 billing only, so nothing here looks into the future; the
    replay only reveals the existing labels in date order.
    """
    months = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="MS")
    pos = y == 1
    d = pd.to_datetime(excl_date[pos])
    rows = []
    for m in months:
        cutoff = min(m + pd.offsets.MonthEnd(0), pd.Timestamp(end))
        seen = np.asarray(d <= cutoff)
        row = {"month": m, "Excluded so far": int(seen.sum()), "New this month": int((seen & np.asarray(d >= m)).sum()),
               RANDOM: budget * int(seen.sum())}
        for label, mask in flags.items():
            row[label] = int((mask[pos] & seen).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def confusion(c: Cohort, budget: float, label: str) -> dict[str, int]:
    """2x2 counts when the top ``budget`` share of one ranking is reviewed (pessimistic ties)."""
    mask = flagged(c, budget)[label]
    pos = c.y == 1
    return {"reviewed": int(mask.sum()), "tp": int((mask & pos).sum()), "fp": int((mask & ~pos).sum()),
            "fn": int((~mask & pos).sum()), "tn": int((~mask & ~pos).sum())}


def effort_to_find(c: Cohort, targets: tuple[float, ...] = (0.25, 0.5, 0.75)) -> pd.DataFrame:
    """Providers that must be reviewed, from the top of each ranking, to find each share of the positives."""
    need = [math.ceil(t * c.n_pos) for t in targets]
    rows = []
    for name, label in SERIES.items():
        order = rank_order(c.rankings[name], c.y, ties="pessimistic")
        positions = np.flatnonzero(c.y[order] == 1)  # 0-based ranks of the positives, best first
        rows.append({"Method": label, **{t: int(positions[k - 1]) + 1 for t, k in zip(targets, need, strict=True)}})
    # a random order finds the k-th of P positives after about k*(n+1)/(P+1) providers on average
    rows.append({"Method": RANDOM, **{t: round(k * (c.n + 1) / (c.n_pos + 1)) for t, k in zip(targets, need,
                                                                                          strict=True)}})
    return pd.DataFrame(rows)


def pipeline_status(root: Path = ROOT) -> pd.DataFrame:
    rows = []
    for step, rel in ARTIFACTS:
        p = root / rel
        rows.append({"Step": step, "Output": rel, "Present": p.exists(),
                     "Last written (UTC)": pd.Timestamp(p.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")
                     if p.exists() else "—"})
    return pd.DataFrame(rows)


def sources(root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """Downloaded files from the D1 manifest (grouped reinstatement files) and the LEIE summary."""
    path = root / "data/raw/manifest.json"
    if not path.exists():
        return pd.DataFrame(), {}
    m = json.loads(path.read_text())
    files = m.get("files", {})
    rows, rein = [], [v for k, v in files.items() if k.startswith("leie_rein/")]
    for name, f in files.items():
        if name.startswith("leie_rein/"):
            continue
        rows.append({"File": name, "Size (MB)": f.get("bytes", 0) / 1e6, "Fetched (UTC)": f.get("fetched_at", "")})
    if rein:
        rows.append({"File": f"leie_rein/ ({len(rein)} monthly files)", "Size (MB)": sum(f.get("bytes", 0) for f in rein) / 1e6,
                     "Fetched (UTC)": max(f.get("fetched_at", "") for f in rein)})
    return pd.DataFrame(rows), m.get("leie", {})
