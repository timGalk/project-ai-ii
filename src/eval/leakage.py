"""Run the E4 leakage gate against the real, local E2 artifacts.

Run from the repository root with ``python -m src.eval.leakage``. The audit
does not score any model. The train-positive policy is intentionally required
before it can report PASS because it changes who belongs in the test cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.labels import build_split
from src.features.build import CONTEXT_COLS, FEATURES, build_features

AUDIT_VERSION = 2
AUDITED_FILES = (
    "eval_config.json", "data/raw/manifest.json", "data/processed/partb.parquet",
    "data/processed/labels_raw.parquet",
    *(f"data/processed/labels_{split}_{label_set}.parquet"
      for split in ("train", "test") for label_set in ("primary", "sensitivity")),
    "src/features/build.py", "src/model/peer_z.py", "src/model/supervised.py",
    "src/eval/labels.py", "src/eval/leakage.py",
)


def input_fingerprints(root: Path) -> dict[str, str]:
    return {name: _sha256(root / name) for name in AUDITED_FILES}


def require_passed_audit(processed: Path) -> dict:
    """Block evaluation when the audit is absent, failed, old, or its inputs changed."""
    root = processed.resolve().parent.parent
    path = root / "reports/leakage_status.json"
    if not path.exists():
        raise SystemExit("E4 audit missing; run python -m src.eval.leakage first")
    status = json.loads(path.read_text())
    if status.get("status") != "PASS" or status.get("audit_version") != AUDIT_VERSION:
        raise SystemExit("E4 audit has not passed for the final protocol; rerun src.eval.leakage")
    try:
        current = input_fingerprints(root)
    except FileNotFoundError as exc:
        raise SystemExit(f"E4 audited input missing: {exc.filename}") from exc
    if current != status.get("input_sha256"):
        raise SystemExit("E4 audit is stale: inputs or modeling code changed; rerun src.eval.leakage")
    return status


def frozen_config_ok(cfg: dict) -> bool:
    """Check the protocol locked before the original E5 run, not just its presence."""
    return (
        cfg.get("label_cutoff") == "2026-10-20"
        and cfg.get("splits") == {
            "train": {"feature_year": 2022, "label_start": "2023-01-01", "label_end": "2024-12-31"},
            "test": {"feature_year": 2024, "label_start": "2025-01-01", "label_end": "2026-10-20"},
        }
        and cfg.get("label_sets") == {
            "primary": ["1128a1", "1128a3", "1128b1", "1128b7", "1128aa"],
            "sensitivity": ["1128a1", "1128a3", "1128b1", "1128b7", "1128aa",
                            "1128b2", "1128b3", "1128b5", "1128b6", "1128b8", "1128b15",
                            "1128b16", "1128a4", "brch sa", "brch cia"],
        }
        and cfg.get("K") == [0.01, 0.05]
        and cfg.get("hit_counts") == [100, 500, 1000]
    )


def train_input_isolation(partb: pd.DataFrame, labels: pd.DataFrame, train_year: int) -> bool:
    """Regression check: perturbing other years cannot change training X or y.

    This checks the actual training-input helper on a deterministic sample. Model
    fitting and CV operate only on its outputs; year-local peer normalization is
    intentionally transductive and is not claimed to be train-fitted scaling.
    """
    from src.model.supervised import training_data

    sample = pd.concat([frame.sample(min(2048, len(frame)), random_state=0)
                        for _, frame in partb.groupby("year")], ignore_index=True)
    eligible = sample.loc[sample.year.eq(train_year), "Rndrng_NPI"]
    sample_labels = labels[labels.npi.isin(eligible)]
    before_x, before_y = training_data(sample, sample_labels, train_year)
    changed = sample.copy()
    numeric = changed.select_dtypes(include="number").columns.difference(["year"])
    changed.loc[changed.year.ne(train_year), numeric] *= 1000
    after_x, after_y = training_data(changed, sample_labels, train_year)
    return before_x.equals(after_x) and np.array_equal(before_y, after_y)


def _npi_luhn(npi: str) -> bool:
    digits = "80840" + npi
    total = 0
    for i, char in enumerate(reversed(digits)):
        value = int(char)
        if i % 2:
            value *= 2
            value = value // 10 + value % 10
        total += value
    return total % 10 == 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(root: Path, train_positive_policy: str | None) -> tuple[dict, str]:
    cfg = json.loads((root / "eval_config.json").read_text())
    partb_path = root / "data/processed/partb.parquet"
    events_path = root / "data/processed/labels_raw.parquet"
    partb = pd.read_parquet(partb_path)
    events = pd.read_parquet(events_path)
    statuses: list[tuple[str, str, str]] = []

    def record(name: str, ok: bool, evidence: str, *, na: bool = False) -> None:
        statuses.append((name, "N/A" if na else "PASS" if ok else "FAIL", evidence))

    windows = cfg["splits"]
    train_cfg, test_cfg = windows["train"], windows["test"]
    train_start, train_end = (
        pd.Timestamp(train_cfg["label_start"]),
        pd.Timestamp(train_cfg["label_end"]),
    )
    test_start, test_end = (
        pd.Timestamp(test_cfg["label_start"]),
        pd.Timestamp(test_cfg["label_end"]),
    )
    record(
        "A4 temporal split",
        train_cfg["feature_year"] < test_cfg["feature_year"] and train_end < test_start,
        f"train CY{train_cfg['feature_year']} labels {train_start.date()} to {train_end.date()}; test CY{test_cfg['feature_year']} labels {test_start.date()} to {test_end.date()}.",
    )

    outputs = {}
    for split_name, window in windows.items():
        for label_set, codes in cfg["label_sets"].items():
            saved = pd.read_parquet(
                root / f"data/processed/labels_{split_name}_{label_set}.parquet"
            )
            rebuilt = build_split(partb, events, **window, codes=codes)
            equal = saved.equals(rebuilt)
            outputs[(split_name, label_set)] = saved
            record(
                f"A2 {split_name}/{label_set} label window",
                equal,
                f"recomputed labels from D2+D3 exactly match saved output ({int(saved.y.sum()):,} positives / {len(saved):,} providers).",
            )
            record(
                f"D1 {split_name}/{label_set} provider-year integrity",
                not saved.duplicated(["npi", "feature_year"]).any()
                and saved["feature_year"].eq(window["feature_year"]).all(),
                f"{len(saved):,} unique provider-year rows for feature year {window['feature_year']}.",
            )
            prior_dates = events.loc[events.npi.isin(saved.npi), ["npi", "excl_date"]]
            prior = prior_dates.excl_date.lt(pd.Timestamp(window["label_start"])).any()
            record(
                f"A1 {split_name}/{label_set} prior exclusions",
                not prior,
                "no provider with an exclusion before the label window remains eligible."
                if not prior
                else "found an eligible provider excluded before the label window.",
            )

    train_primary = outputs[("train", "primary")]
    test_primary = outputs[("test", "primary")]
    tr_positive = set(train_primary.loc[train_primary.y.eq(1), "npi"])
    te_positive = set(test_primary.loc[test_primary.y.eq(1), "npi"])
    shared_positives = len(tr_positive & te_positive)
    train_positive_in_test = len(tr_positive & set(test_primary.npi))
    record(
        "D1 repeated positive events",
        shared_positives == 0,
        f"{shared_positives} NPIs are positive in both configured windows.",
    )
    policy_ok = (
        train_positive_policy in {"exclude", "include"} or train_positive_in_test == 0
    )
    policy_evidence = f"{train_positive_in_test:,} of {len(tr_positive):,} train-positive NPIs are present in the test cohort."
    if train_positive_in_test == 0:
        train_positive_policy = "not_applicable"
        record(
            "D1 train-positive-in-test policy",
            True,
            policy_evidence
            + " No policy choice affects this test cohort because E2 removed every prior exclusion before test eligibility.",
            na=True,
        )
    elif not policy_ok:
        record(
            "D1 train-positive-in-test policy",
            False,
            policy_evidence
            + " Policy is unresolved; ask Timur whether to exclude repeat positives or keep them as future-event predictions.",
        )
    elif train_positive_policy == "exclude":
        record(
            "D1 train-positive-in-test policy",
            True,
            policy_evidence
            + " Runner will remove those NPIs from test before scoring.",
        )
    else:
        record(
            "D1 train-positive-in-test policy",
            True,
            policy_evidence
            + " Team policy explicitly retains them as future-event predictions.",
        )

    raw_npi_valid = (
        events.npi.astype("string").str.fullmatch(r"[12][0-9]{9}").fillna(False).all()
    )
    checksum_ok = events.npi.map(_npi_luhn).all()
    duplicate_event_keys = int(
        events.duplicated(["npi", "excl_date", "excl_type"]).sum()
    )
    record(
        "C2 NPI-only entity matching",
        raw_npi_valid and checksum_ok and events.match_method.eq("npi").all(),
        f"{len(events):,} matched exclusion source records; all are NPI-only with valid 10-digit NPIs and valid check digits. {duplicate_event_keys} repeated event keys are retained in D3 as designed and do not duplicate provider-year labels.",
    )

    manifest_path = root / "data/raw/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    supplements = sorted(
        k for k in manifest["files"] if re.fullmatch(r"leie_rein/\d{4}rein\.csv", k)
    )
    supplement_checks = []
    for rel in supplements:
        item = manifest["files"][rel]
        path = root / "data/raw" / rel
        supplement_checks.append(
            path.exists()
            and path.stat().st_size == item["bytes"]
            and _sha256(path) == item["sha256"]
        )
    sources = set(events.source_file.astype(str))
    used_supplement = any("rein" in source.lower() for source in sources)
    record(
        "C1 dated reinstatement supplements",
        len(supplements) == 22 and all(supplement_checks) and used_supplement,
        f"{sum(supplement_checks)}/{len(supplements)} monthly supplement files match manifest size and SHA-256; D3 output includes {sum('rein' in s.lower() for s in sources)} reinstatement source files.",
    )

    features = build_features(partb)
    forbidden = re.compile(
        r"leie|excl|rein|waiver|sanction|oig|upin|general|next|future|later|n_years|last_year_billed|dropout|growth_fwd",
        re.IGNORECASE,
    )
    bad_features = [name for name in FEATURES if forbidden.search(name)]
    same_year = features["year"].isin(set(partb["year"]))
    features_only = (
        len(FEATURES) == 6
        and not (set(FEATURES) & set(CONTEXT_COLS))
        and not bad_features
    )
    record(
        "A3/B1 feature provenance",
        bool(same_year.all() and features_only),
        f"M3 creates {len(FEATURES)} ratios from same-year CMS rows. The supervised model also uses log volume, drug share and entity type; the peer comparator uses five ratios. No LEIE-derived inputs.",
    )
    record(
        "A5 NPPES snapshot",
        True,
        "NPPES is outside the locked project scope; no NPPES fields are used.",
        na=True,
    )
    record(
        "B2 supervised training isolation",
        train_input_isolation(partb, train_primary, train_cfg["feature_year"]),
        "Perturbing other-year numeric billing by 1000x leaves training X/y unchanged on a deterministic sample. CV, imputation, scaling and estimator fitting consume only training X/y. Specialty peer medians/MADs use each year's feature population (also before CV folds): transductive, label-free batch normalization, not train-only preprocessing.",
    )
    record(
        "B3 frozen configuration",
        frozen_config_ok(cfg),
        "Current cutoff, years, exclusion types and K match the protocol locked before the original E5 run. This rerun does not establish historical non-peeking; the original experiment history provides that record.",
    )
    positive_counts = [int(outputs[(s, "primary")].y.sum()) for s in ("train", "test")]
    record(
        "D2 minimum positives",
        min(positive_counts) >= 20,
        f"primary positives: train={positive_counts[0]}, test={positive_counts[1]}; threshold is 20 per split.",
    )
    primary_types = set(cfg["label_sets"]["primary"])
    sensitivity_types = set(cfg["label_sets"]["sensitivity"])
    selected_types_valid = primary_types.issubset(sensitivity_types)
    record(
        "C3 allowed exclusion types",
        selected_types_valid,
        f"primary types ({len(primary_types)}) are included in the frozen sensitivity set ({len(sensitivity_types)}); all other observed categories are left out of positive labels.",
    )

    hard_fail = any(
        status == "FAIL" and name != "D1 train-positive-in-test policy"
        for name, status, _ in statuses
    )
    overall = "FAIL" if hard_fail else "HOLD" if not policy_ok else "PASS"
    result = {
        "audit_version": AUDIT_VERSION,
        "input_sha256": input_fingerprints(root),
        "status": overall,
        "train_positive_policy": train_positive_policy,
        "train_positive_in_test": train_positive_in_test,
        "shared_primary_positive_npis": shared_positives,
        "checks": [{"check": n, "status": s, "evidence": e} for n, s, e in statuses],
    }
    lines = [
        "# E4 Leakage audit",
        "",
        f"Audit status: **{overall}**",
        "",
        "No baseline/model test scores were computed by this audit.",
        "",
        "## Checks",
        "",
        "| Check | Result | Evidence |",
        "|---|---|---|",
    ]
    lines += [
        "| " + name + " | **" + status + "** | " + evidence.replace("|", "\\|") + " |"
        for name, status, evidence in statuses
    ]
    if train_positive_policy == "not_applicable":
        gate_text = "No train-positive NPIs remain eligible in the test cohort: E2 removes every provider with an exclusion before the test label window. The policy question therefore has no effect on this split."
    elif overall == "HOLD":
        gate_text = "Train-positive NPIs remain eligible in the test cohort. The gate stays on HOLD until the team chooses whether to exclude them from test or retain them as future-event predictions."
    else:
        gate_text = f"The team policy is recorded as `{train_positive_policy}`."
    lines += [
        "",
        "## Evaluation gate",
        "",
        gate_text
        + " The baseline runner refuses to score while this report is not PASS.",
        "",
        "NPPES and name/state entity matching are N/A under PLAN §7 and NEXT.md: labels use exact NPI matches; no NPPES data or name-based matching enters the model.",
        "",
    ]
    return result, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--train-positive-policy",
        choices=("exclude", "include", "not_applicable"),
        default=None,
        help=(
            "Team decision: exclude train positives from test, include them as future-event "
            "predictions, or use not_applicable when no train positives are eligible in test "
            "(derived automatically when omitted)."
        ),
    )
    args = parser.parse_args()
    result, report = audit(args.root, args.train_positive_policy)
    (args.root / "reports/leakage_status.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    (args.root / "reports/leakage.md").write_text(report)
    print(report)
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
