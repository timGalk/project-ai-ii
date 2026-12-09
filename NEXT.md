# Integration status — 9 Dec 2026

The working tree now contains the data, labels, leakage audit, supervised model,
peer variants, evaluation, SHAP, figure and runner modules previously separated
across branches. PLAN.md preserves the original 7 Dec design; REPORT.md and
README.md describe the final supervised/transductive design.

## Completed implementation

- `run.py` covers the primary pipeline; `--include-posthoc` adds the optional
  RF/workload analysis. Every evaluated score variant has a preceding step.
- `requirements.txt` includes both SHAP and matplotlib.
- E4 checks actual training-input isolation and frozen config values. Evaluation
  blocks failed, missing and stale audits using input/code fingerprints.
- The explanation list uses E2 test eligibility, not all billing providers.
- The OOF workload analysis is explicitly exploratory. Unsupported conformal
  guarantees, model-family conclusions and fraud-precision claims were removed.

## Verified in this checkout

- 212 tests passed, 2 skipped, including all real SHAP tests.
- The final post-hoc update also passes its 8 targeted tests; comparisons now use saved primary predictions rather than an unchecked refit.
- Ruff and `git diff --check` pass.
- E4 passes on the real processed inputs, including final-protocol B2/B3 checks.
- E5 reran from saved scores with 10,000 paired bootstrap draws; its generated
  report exactly matches the original frozen experiment report.
- The recall figure was regenerated. TreeSHAP was rerun for all 12,968 eligible
  top-1% providers; the ranked providers and top-three reason labels are unchanged.
- A dry run resolves all 13 steps, including the optional post-hoc analysis.

## SHAP finalized

- The real-data HGB refit reproduces all saved CY2024 scores exactly (maximum gap 0.0).
- TreeSHAP was run for 12,968 of 1,296,723 eligible providers.
- Mode: tree-path-dependent, raw model log-odds. Maximum additivity error is
  1.78e-15; the serialized contributions were independently checked.
- Provider order and all top-three feature labels match the previous list.
- `data/processed/top_list_2024.csv` has regenerated reason text;
  `data/processed/top_list_2024_shap.parquet` retains full-precision contributions,
  baseline and model output. Both provider-level files are git-ignored.
- `reports/shap_validation.json` records numerical checks and package versions;
  `reports/top_list_reasons.md` contains regenerated aggregates only.
- Missing feature descriptions, non-finite attribution checks and custom review-share
  labels have regression coverage. Real TreeSHAP tests all pass.

## Verification limits

- The private D4 worksheet is absent. Its original 50/50 report is retained, not
  represented as a new manual review. Supply a reviewer-completed worksheet to
  rerun `python -m src.data.quality report`.
- The current working tree has not been pushed or merged. Live remote status was
  unavailable during review; integrated changes came from the local Git objects.

## Reproduce verification

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.eval.leakage
python run.py --from explain
# To reproduce training and every primary output from the recorded raw files:
python run.py
```

Do not select a different primary model after inspecting test results. Preserve
source manifests if exact numerical reproduction is needed.
