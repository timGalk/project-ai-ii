"""Score the three E3 baselines after the E4 leakage gate passes.

Run from the repository root with ``python -m src.eval.run_baselines``. This
command is deliberately gated by ``reports/leakage_status.json`` and a team
decision on how to handle train-positive providers in the test cohort.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.eval.baselines import (
    peer_zscore_baseline,
    random_baseline,
    rank_unscored_last,
    total_payment_baseline,
)
from src.eval.metrics import paired_bootstrap, summarize_at_k
from src.features.build import NPI_COL, SPECIALTY_COL, build_features

BOOTSTRAP_REPLICATES = 10_000


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    rows = [
        [str(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]
    widths = [
        max(len(columns[i]), *(len(row[i]) for row in rows))
        for i in range(len(columns))
    ]
    header = (
        "| "
        + " | ".join(columns[i].ljust(widths[i]) for i in range(len(columns)))
        + " |"
    )
    rule = "| " + " | ".join("-" * widths[i] for i in range(len(columns))) + " |"
    body = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(columns))) + " |"
        for row in rows
    ]
    return "\n".join([header, rule, *body])


def run(root: Path, train_positive_policy: str) -> str:
    status_path = root / "reports/leakage_status.json"
    if not status_path.exists():
        raise SystemExit(
            "E4 has not been run; first run python -m src.eval.leakage --train-positive-policy ..."
        )
    status = json.loads(status_path.read_text())
    if status.get("status") != "PASS":
        raise SystemExit(
            f"E4 status is {status.get('status')}; baseline scoring is blocked until E4 passes"
        )
    if status.get("train_positive_policy") != train_positive_policy:
        raise SystemExit(
            "the train-positive policy differs from the policy recorded by the passing E4 audit"
        )

    cfg = json.loads((root / "eval_config.json").read_text())
    partb = pd.read_parquet(root / "data/processed/partb.parquet")
    test_window = cfg["splits"]["test"]
    population = build_features(partb)
    population = population.loc[population.year.eq(test_window["feature_year"])].copy()
    npi = population[NPI_COL].astype("string")
    if npi.duplicated().any():
        raise SystemExit("test feature population has duplicate NPIs")
    population[NPI_COL] = npi.to_numpy()

    primary = pd.read_parquet(root / "data/processed/labels_test_primary.parquet")
    eligible_npis = set(primary.npi.astype("string"))
    population = (
        population.loc[population[NPI_COL].isin(eligible_npis)]
        .copy()
        .reset_index(drop=True)
    )
    if set(population[NPI_COL]) != eligible_npis or len(population) != len(
        eligible_npis
    ):
        raise SystemExit(
            "test feature rows do not exactly match the E2 eligible provider cohort"
        )
    npi = population[NPI_COL].astype("string")

    labels = {}
    for label_set in ("primary", "sensitivity"):
        frame = pd.read_parquet(
            root / f"data/processed/labels_test_{label_set}.parquet"
        )
        labels[label_set] = (
            frame.set_index("npi")["y"].reindex(npi).fillna(0).astype("int8")
        )
    if train_positive_policy == "exclude":
        train = pd.read_parquet(root / "data/processed/labels_train_primary.parquet")
        removed = set(train.loc[train.y.eq(1), "npi"])
        keep = ~npi.isin(removed)
        population = population.loc[keep].reset_index(drop=True)
        npi = population[NPI_COL].astype("string")
        labels = {
            name: values.reindex(npi).fillna(0).astype("int8")
            for name, values in labels.items()
        }

    scored = {
        f"random_seed{seed}": random_baseline(population, seed=seed)
        for seed in range(5)
    }
    scored["total_payment"] = total_payment_baseline(population)
    scored["peer_z_payment_by_specialty"] = peer_zscore_baseline(
        population,
        group_cols=SPECIALTY_COL,
        robust=True,
        min_size=30,
        fallback="global",
        log1p=True,
    )
    ks = [*cfg["hit_counts"], *cfg["K"]]
    rows = []
    headline_rows = []
    for label_set, y in labels.items():
        for name, raw_scores in scored.items():
            scores = rank_unscored_last(raw_scores.reindex(npi))
            score_values = scores.to_numpy()
            label_values = y.to_numpy()
            summary = summarize_at_k(
                score_values,
                label_values,
                ks,
                ids=npi.to_numpy(),
                ties="pessimistic",
            )
            summary.insert(0, "baseline", name)
            summary.insert(0, "label_set", label_set)
            rows.append(summary)
            interval = paired_bootstrap(
                score_values,
                score_values,
                label_values,
                n=BOOTSTRAP_REPLICATES,
                seed=0,
                ids=npi.to_numpy(),
                ties="pessimistic",
            ).query('comparison == "a"').set_index("metric")
            headline_rows.append(
                {
                    "label_set": label_set,
                    "baseline": name,
                    "roc_auc": f"{interval.loc['roc_auc', 'estimate']:.3f}",
                    "roc_auc_95%_CI": (
                        f"[{interval.loc['roc_auc', 'ci_low']:.3f}, "
                        f"{interval.loc['roc_auc', 'ci_high']:.3f}]"
                    ),
                    "recall_at_1%": f"{interval.loc['recall_at_1pct', 'estimate']:.3f}",
                    "recall_at_1%_95%_CI": (
                        f"[{interval.loc['recall_at_1pct', 'ci_low']:.3f}, "
                        f"{interval.loc['recall_at_1pct', 'ci_high']:.3f}]"
                    ),
                }
            )
    table = pd.concat(rows, ignore_index=True)
    headline = pd.DataFrame(headline_rows)
    policy_text = {
        "exclude": "exclude train-positive NPIs from test",
        "include": "retain train-positive NPIs as future-event predictions",
        "not_applicable": "no train-positive NPIs are eligible in test",
    }[train_positive_policy]
    lines = [
        "# E3 Baseline Results",
        "",
        "Scored after E4 passed. These are baseline-only results; model comparison is E5.",
        "",
        f"Train-positive policy: **{policy_text}**.",
        "",
        "Peer z-score statistics are computed within the unlabeled 2024 test cohort. It uses no test labels; interpret it as a transductive unsupervised baseline.",
        "Unscored peer-z rows are retained and ranked last. Ties use the pessimistic rule with ascending NPI identifiers.",
        "",
        "## AUC and Recall@1% (95% stratified bootstrap CIs)",
        "",
        f"Intervals use {BOOTSTRAP_REPLICATES:,} stratified bootstrap replicates, resampling positives and unlabelled providers separately; model scores are held fixed.",
        "",
        _markdown_table(headline),
        "",
        "A high lift from one hit is unstable. In particular, the primary total-payment result at K=1000 has one hit among 51 positives; do not cite its lift on its own.",
        "",
        "## Hit-count and ranking metrics",
        "",
        _markdown_table(table),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--train-positive-policy",
        choices=("exclude", "include", "not_applicable"),
        required=True,
        help="Must match the policy recorded by the passing E4 audit; use not_applicable when no train positives are eligible in test.",
    )
    parser.add_argument("--out", type=Path, default=Path("reports/baselines.md"))
    args = parser.parse_args()
    report = run(args.root, args.train_positive_policy)
    out = args.out if args.out.is_absolute() else args.root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
