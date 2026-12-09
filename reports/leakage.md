# E4 Leakage audit

Audit status: **PASS**

No baseline/model test scores were computed by this audit.

## Checks

| Check | Result | Evidence |
|---|---|---|
| A4 temporal split | **PASS** | train CY2022 labels 2023-01-01 to 2024-12-31; test CY2024 labels 2025-01-01 to 2026-10-20. |
| A2 train/primary label window | **PASS** | recomputed labels from D2+D3 exactly match saved output (85 positives / 1,230,281 providers). |
| D1 train/primary provider-year integrity | **PASS** | 1,230,281 unique provider-year rows for feature year 2022. |
| A1 train/primary prior exclusions | **PASS** | no provider with an exclusion before the label window remains eligible. |
| A2 train/sensitivity label window | **PASS** | recomputed labels from D2+D3 exactly match saved output (109 positives / 1,230,281 providers). |
| D1 train/sensitivity provider-year integrity | **PASS** | 1,230,281 unique provider-year rows for feature year 2022. |
| A1 train/sensitivity prior exclusions | **PASS** | no provider with an exclusion before the label window remains eligible. |
| A2 test/primary label window | **PASS** | recomputed labels from D2+D3 exactly match saved output (51 positives / 1,296,723 providers). |
| D1 test/primary provider-year integrity | **PASS** | 1,296,723 unique provider-year rows for feature year 2024. |
| A1 test/primary prior exclusions | **PASS** | no provider with an exclusion before the label window remains eligible. |
| A2 test/sensitivity label window | **PASS** | recomputed labels from D2+D3 exactly match saved output (60 positives / 1,296,723 providers). |
| D1 test/sensitivity provider-year integrity | **PASS** | 1,296,723 unique provider-year rows for feature year 2024. |
| A1 test/sensitivity prior exclusions | **PASS** | no provider with an exclusion before the label window remains eligible. |
| D1 repeated positive events | **PASS** | 0 NPIs are positive in both configured windows. |
| D1 train-positive-in-test policy | **N/A** | 0 of 85 train-positive NPIs are present in the test cohort. No policy choice affects this test cohort because E2 removed every prior exclusion before test eligibility. |
| C2 NPI-only entity matching | **PASS** | 9,191 matched exclusion source records; all are NPI-only with valid 10-digit NPIs and valid check digits. 18 repeated event keys are retained in D3 as designed and do not duplicate provider-year labels. |
| C1 dated reinstatement supplements | **PASS** | 22/22 monthly supplement files match manifest size and SHA-256; D3 output includes 22 reinstatement source files. |
| A3/B1 feature provenance | **PASS** | M3 creates 6 per-unit candidates from each provider's same-year CMS row; M4 scores 5 after dropping drug_pymt_share. Volume totals are context only; no LEIE/NPPES/future feature names enter the model. |
| A5 NPPES snapshot | **N/A** | NPPES is outside the locked project scope; no NPPES fields are used. |
| B2 train-only model fitting | **PASS** | PeerZModel.fit(train) estimates medians/MADs on the supplied train frame; report baseline peer-z is unsupervised and must be documented as fit on the test-year cohort. |
| B3 frozen configuration | **PASS** | eval_config.json freezes label cutoff 2026-10-20, code sets, years and K before any evaluation report exists. |
| D2 minimum positives | **PASS** | primary positives: train=85, test=51; threshold is 20 per split. |
| C3 allowed exclusion types | **PASS** | primary types (5) are included in the frozen sensitivity set (15); all other observed categories are left out of positive labels. |

## Evaluation gate

No train-positive NPIs remain eligible in the test cohort: E2 removes every provider with an exclusion before the test label window. The policy question therefore has no effect on this split. The baseline runner refuses to score while this report is not PASS.

NPPES and name/state entity matching are N/A under PLAN §7 and NEXT.md: labels use exact NPI matches; no NPPES data or name-based matching enters the model.
