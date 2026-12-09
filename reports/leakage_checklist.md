# E4 final-protocol checklist

Run `python -m src.eval.leakage` after generating E2 labels and before evaluating
saved scores. The original November research checklist is preserved in
`research/evaluation_leakage_draft.md`; it is not the final protocol.

| Check | Current implementation |
|---|---|
| Temporal ordering | CY2022/CY2024 features, subsequent non-overlapping label windows |
| Eligibility | Rebuild primary/sensitivity labels and compare exactly with saved cohorts |
| Prior exclusions | No provider excluded before the label window remains eligible |
| Provider identity | Unique NPI/year rows; exact NPI matching and check digits |
| Repeated positives | No positive NPI shared across windows; document any train-positive/test overlap |
| Reinstatement provenance | All 22 monthly files match recorded sizes and SHA-256 hashes |
| Feature provenance | Same-year CMS ratios, log volume, drug share and entity type; no LEIE inputs |
| Training isolation | Perturb other-year billing; actual training-input helper must return identical X/y |
| Frozen protocol | Cutoff, years, exclusion types and K equal the original protocol |
| Positive counts | At least 20 primary positives in each split |
| Sensitivity types | Primary exclusion codes are included in the sensitivity set |

## Explicit scope of B2

Supervised estimator fitting, imputation and scaling use training data only;
CV fits those operations within each training fold. Specialty peer medians/MADs
are intentionally computed from each year's entire feature population, including
validation-fold features before CV. This is transductive, label-free batch
normalization. Do not describe the whole pipeline as strictly train-fitted
preprocessing. A perturbation regression check is evidence for the actual helper,
not a proof that every possible future implementation is leakage-free.

## Gate and provenance

`reports/leakage_status.json` records PASS/FAIL plus fingerprints of the processed
billing data, four label files, raw-event table, source manifest, config and
relevant feature/model/audit code. Final evaluation, baselines, figures, SHAP and
post-hoc commands refuse missing, failed, old-version or stale audits.

A rerun validates the current protocol. It does not prove that no one inspected
test results before the historical model decision; preserve the experiment
history for that claim. The audit also does not replace the human D4 match review
or remove the selection bias of a current LEIE snapshot.
