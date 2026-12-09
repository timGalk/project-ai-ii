# Healthcare Fraud Risk Ranking: Report

**Team:** Timur Halkin (lead) · Jakub Gruszka (data) · Nazarii Zavhorodnii (evaluation)
**Context:** AI2 lab · **Date:** 10 Dec 2026 · **Code:** this repository

> Results originate from the frozen 9 Dec experiments. The integrated runner reproduces their protocol; repeated runs are verification, not new independent test evaluations. Post-hoc analyses are explicitly exploratory.

---

## Summary

We rank ~1.3M Medicare Part B providers by billing-fraud risk using only public CMS data, with HHS-OIG exclusions (LEIE) as weak labels. A supervised gradient-boosted model is trained on 2022 billing against exclusions in 2023–24, then tested **out of time** on 2024 billing against exclusions in 2025-01 to 2026-10.

**Headline result.** On the test year (51 excluded providers among 1,296,723), the supervised model reaches **AUC 0.700 [95% CI 0.629–0.766]**, compared with **0.537** for ranking by total Medicare payment. The difference is **+0.163 AUC [0.052–0.272]**, Wilcoxon p = 0.008, and it holds on a broader label set (0.691, 60 positives). The gain comes from moving excluded providers up through the **middle** of the ranking, not into the very top: the top 1% (12,968 providers) contains 1 of the 51, the same as the payment baseline. An unsupervised peer-comparison score did no better than the baselines (AUC 0.551).

---

## 1. Problem

- Billing fraud (overbilling, services never provided) is costly. The 2025 US national takedown alone alleged $14.6B in intended loss across 324 defendants ([DOJ](https://www.justice.gov/opa/pr/national-health-care-fraud-takedown-results-324-defendants-charged-connection-over-146)).
- Investigator time is limited, so the useful output is a **priority list**: who to look at first.
- There are almost no confirmed fraud labels. The closest public signal is the OIG exclusion list (LEIE). It is a **weak, positive-only** label: an excluded provider is a positive, but everyone else is *unlabelled*, not "clean".

## 2. Data

| Source | Use | Years / size |
|---|---|---|
| CMS Medicare Physician & Other Practitioners, *by Provider* | Features, peer groups | CY2022: 1,230,293 providers, 103 specialties. CY2024: 1,296,739 providers, 113 specialties |
| HHS-OIG LEIE (`UPDATED.csv`, Nov 2026 release, + 22 monthly reinstatement files 2501–2610) | Labels | 84,224 rows; labels capped at the 2026-10-20 cutoff |

- **Suppression:** providers with fewer than 11 beneficiaries are not in the CMS file. Suppressed drug/medical sub-counts (11.7% of rows) stay missing and are never imputed as 0 (`research/data_cms.md`, `src/data/clean.py`).
- **Matching** is on exact NPI only (9,290 LEIE events with a valid NPI; `reports/d3_match_counts.md`). In 2021–2026, 99% of excluded physicians already carry an NPI in LEIE. The excluded people without one are mostly non-billing staff, so name matching would add only about 0–5 positives (`research/data_leie_nppes.md`).
- **Not used:** NPPES, the HCPCS-level *by Provider & Service* file, and third-party datasets. OpenMedicare is reference only (it pools years and was trained on LEIE), and the Kaggle set is synthetic (`research/data_third_party.md`).
- **Data-quality gate (D4):** the existing `reports/data_quality.md` records 50/50 confirmed NPI matches (100%; exact 95% CI 92.9–100%) and 100% coverage of the five peer-model ratios in both years. Its private hand-check worksheet is not present in this checkout, so that manual result has not been independently reverified during integration. The 95% gate applies to the point estimate, not the confidence bound.

## 3. Labels and split

- **Positive:** a provider billing Part B in the feature year whose LEIE exclusion falls in the label window, with a fraud-related exclusion type: `1128a1, 1128a3, 1128b1, 1128b7, 1128aa` (`research/evaluation_labels.md`). License revocations, patient abuse and loan defaults are not counted. `1128aa` is kept, but its meaning is not confirmed by OIG.
- **Sensitivity label set:** adds billing-adjacent and derivative exclusion types (R4).
- **Split (out of time, `eval_config.json`):**

| Split | Features | Label window | Providers | Positives (primary / sensitivity) | Base rate (primary) |
|---|---|---|---:|---:|---:|
| Train | CY2022 | 2023-01-01 → 2024-12-31 | 1,230,281 | 85 / 109 | 0.0069% |
| Test | CY2024 | 2025-01-01 → 2026-10-20 | 1,296,723 | 51 / 60 | 0.0039% |

- **Leakage controls:** E2 drops providers excluded before their label window (12 in train, 16 in test). No provider is positive in both windows, and test labels start after the last feature day. The integrated E4 audit (`reports/leakage.md`) checks cohort integrity, training-input isolation, the frozen evaluation configuration and dated supplement hashes. Estimator fitting uses training data; peer statistics use same-year feature populations (§4). A passing audit covers these checks, not every possible source of bias.

## 4. Method

**Features (M3, `src/features/build.py`).** Per-unit measures per provider-year: services per beneficiary, standardised payment per beneficiary and per service, markup (submitted / allowed), and payment per beneficiary adjusted by the average HCC risk score. M3 also computes the drug share of payment, but it is unusable as a peer feature: 76% of providers bill no drugs, so peers show no spread in most specialties.

**Supervised model (primary, `src/model/supervised.py`).**
- **Inputs:**
  - log per-unit ratios
  - their robust peer z-scores against **same-year** specialty peers
  - log volume (beneficiaries, services, payment), drug share, and an organisation flag
- **Candidates:** class-weighted L2 logistic regressions and one shallow, regularised gradient-boosted tree model.
- **Selection:** repeated stratified 5-fold CV AUC on the **2022 train year only** (`reports/supervised_cv.md`). The gradient-boosted model won (CV AUC 0.724 ± 0.044 vs 0.715 for logistic regression). It was refit on all of train and frozen before the original 2024 evaluation. Verification reruns do not change the selection rule.

**Unsupervised peer z-score (comparator, `src/model/peer_z.py`).** Each per-unit measure (log-scaled) is compared with the provider's specialty peers using a robust z-score, `(x − median) / (1.4826 · MAD)`. The score is `mean(clip(z, 0, 10))`: only billing *above* peers counts. Specialties with fewer than 30 peers fall back to a national comparison by entity type. Because the score is additive, each feature's term is its exact contribution, which gives per-provider reasons (M5).

**Same-year peers.** With peer statistics fitted on 2022, 42% of the 2024 top 1% were centralised flu-vaccine billers. Their median payment per beneficiary rose ~2.7× between the years (vaccine pricing), which is not fraud. Peer statistics are therefore computed within the scored year. This uses features only, never labels (PR #16). It is transductive batch normalization: the whole scored-year population is available. The train-year peer features are likewise computed before CV folds are split, so validation-fold features contribute to peer statistics. Imputation, scaling and estimator fitting remain within each training fold; this is not a strictly inductive preprocessing evaluation.

**Baselines.** Rank by total Medicare payment; a robust peer z-score of total payment within specialty; random (5 seeds).

### Changes from the original plan (made before any test evaluation)
1. **A supervised model was added as the primary model.** The plan (PLAN §7) had an unsupervised peer z-score as the MVP and ruled out supervised/PU learning because positives are scarce. The supervised model is chosen by train-only CV and evaluated once.
2. **Same-year peers instead of train-year peers** for the peer z-score, after a label-free sanity check found the price drift above.
3. **Drug share dropped from the peer z-score** (no spread in most specialties; PR #12).

## 5. Evaluation design

Fixed before scoring the test set (`research/metrics.md`, PLAN §6, `eval_config.json`):

- **Primary:** ROC-AUC (= the mean percentile rank of the positives) and Recall@1%, each with a 95% paired bootstrap CI (10,000 draws, positives and unlabelled resampled separately).
- **Model vs. baseline:** the paired bootstrap of the difference, plus a Wilcoxon signed-rank test on the positives' paired ranks.
- **Secondary:** Recall@5%, hits at 100/500/1000, and average precision.
- **Robustness:** the sensitivity label set, the Spearman correlation of each score with total payment, and the small-practice share of the top 1%.
- Ties in top-K metrics are broken pessimistically (positives last).

## 6. Results

Main comparison numbers come from `reports/evaluation.md`; post-hoc and SHAP summaries come from their separately named reports (test: CY2024 → exclusions 2025-01 to 2026-10).

### 6.1 Main comparison: primary labels (51 positives / 1,296,723 providers)

| Ranking | AUC [95% CI] | Recall@1% | Recall@5% | Hits @100 / 500 / 1000 |
|---|---|---|---|---|
| **Supervised (gradient-boosted)** | **0.700 [0.629, 0.766]** | 0.020 (1/51) | 0.137 | 0 / 0 / 0 |
| Peer z-score (same-year peers) | 0.551 [0.460, 0.642] | 0.039 (2/51) | 0.157 | 0 / 0 / 0 |
| Total payment | 0.537 [0.450, 0.625] | 0.020 (1/51) | 0.118 | 0 / 0 / 1 |
| Peer z on payment | 0.541 [0.450, 0.634] | 0.020 (1/51) | 0.118 | 0 / 0 / 0 |
| Random (mean of 5 seeds) | 0.497 | 0.008 | 0.039 | — |

**Paired differences:**

| Comparison | ΔAUC [95% CI] | ΔRecall@1% [95% CI] | Wilcoxon p |
|---|---|---|---|
| Supervised − total payment | **+0.163 [0.052, 0.272]** | 0.000 [−0.059, 0.059] | 0.008 |
| Supervised − peer z on payment | **+0.159 [0.047, 0.268]** | 0.000 [−0.059, 0.059] | 0.007 |
| Supervised − peer z-score | **+0.149 [0.050, 0.252]** | −0.020 [−0.078, 0.039] | 0.009 |
| Peer z-score − total payment | +0.014 [−0.071, 0.101] | +0.020 [0.000, 0.059] | 0.92 |

**Reading:**
- The supervised model ranks excluded providers clearly higher than every baseline. Its test AUC (0.700) is close to its train CV AUC (0.724), so the signal carried over to a new year.
- The gain sits in the **middle** of the ranking. At the top 1%, all rankings find 1–2 of the 51, and at 100/500/1000 providers almost none. With ~50 positives, those top-K differences cannot be resolved.
- The peer z-score is indistinguishable from the baselines.

### 6.2 Robustness

| Check | Supervised | Peer z-score | Total payment |
|---|---|---|---|
| AUC on sensitivity labels (60 positives) | 0.691 (ΔAUC vs payment +0.169 [0.067, 0.269]) | 0.523 | 0.522 |
| Spearman correlation with total payment | +0.09 | +0.31 | +1.00 |
| Small-practice share of top 1% (cohort: 26.9%) | 32.6% | 23.0% | 2.6% |
| Peer z with train-year (2022) peers, AUC | — | 0.543 | — |

- The supervised score is almost unrelated to total payment, so it is not "expensive = risky".
- It slightly over-represents small practices in its top 1% (32.6% vs 26.9% of the cohort).

![Recall vs review workload](reports/figures/recall_curves.png)

*Recall of the 51 primary test positives against the share of providers reviewed (a) and the share of total Medicare payments reviewed (b). Generated by `python -m src.eval.figures`.*

| | Recall @ 10% of providers | @ 25% of providers | @ 10% of payments |
|---|---|---|---|
| Supervised model | 0.22 | **0.55** | **0.14** |
| Peer z-score | 0.24 | 0.37 | 0.04 |
| Total payment | 0.16 | 0.35 | 0.00 |

- **(a) Providers reviewed.** The supervised model pulls away from the others from about 10% of providers onwards. At the very top, the three rankings are similar, which matches the Recall@1% result.
- **(b) Money reviewed.** Ranking by payment needs ~42% of all Medicare dollars reviewed before it catches a second excluded provider. The supervised model stays above the diagonal throughout: it finds excluded providers without just chasing money.

### 6.3 Post-hoc analyses (`reports/posthoc.md`, after E5)
Neither analysis changed the frozen model or its selection rule.

- **A different model class gives a similar AUC.** A class-weighted random forest scored a train CV AUC of 0.689 ± 0.055, so it would not have been chosen. Its post-hoc test AUC is 0.707 [0.633, 0.780], against 0.700 for the frozen model (ΔAUC +0.007 [−0.068, 0.081]). This comparison does not establish a model-family advantage or prove that no better model exists.
- **How much review a recall target costs** (exploratory calibration using out-of-fold percentiles of the 85 train positives):

| Nominal recall target (not guaranteed) | Approximate review share | Realised test recall |
|---|---|---|
| 50% | 19.5% (~253k providers) | 43.1% |
| 80% | 44.5% (~577k) | 76.5% |
| 90% | 66.5% (~862k) | 90.2% |

These are empirical workload estimates, not split-conformal guarantees. Calibration pools different fold models and fold reference populations, then applies the threshold to a full-data refit. Exchangeability of the original providers alone does not establish exchangeability of those scores; year drift adds another limitation. The approximate review shares also ignore score ties. In this cohort, high recall still requires reviewing a large share of providers. For the distinction between held-out calibration and other conformal procedures, see [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511).

### 6.4 What the top of the list looks like (`reports/top_list_reasons.md`)
Each provider in the supervised model's eligible top 1% gets up to **three largest positive SHAP contributions** as reasons (tree-path-dependent TreeSHAP on the model's raw log-odds output; SHAP values plus the baseline add up to the model output). The provider-level list, `data/processed/top_list_2024.csv`, is the investigator deliverable. It stays out of the repository and this report, because it ties named providers to a risk ranking. Below are aggregates only. The class-weighted model output is not a calibrated fraud probability; descriptive medians in reason text are not the SHAP baseline.

The final explanation run reproduced saved predictions exactly (maximum difference 0.0) and reconstructed model log-odds with maximum absolute error 1.78e-15. Full-precision per-provider contributions are retained privately in `data/processed/top_list_2024_shap.parquet`; aggregate validation and package versions are in `reports/shap_validation.json`.

| Main reason | Share of top 1% (12,968 providers) |
|---|---:|
| Services per beneficiary (higher than typical) | 91.7% |
| Submitted charges / Medicare allowed amount | 6.5% |
| Standardised payment per beneficiary vs specialty peers | 1.8% |

- **Most common reason pair:** high services per beneficiary + payment per beneficiary above specialty peers (68.9%).
- **Example of one provider's reasons, in the list's format:** *"services per beneficiary = 15.3, higher than the median 2.87"*; *"standardised payment per beneficiary vs specialty peers = 2.17, higher than the median 0.00"*.
- **Specialty mix of the top 1%:** internal medicine 19.1%, nurse practitioners 18.5%, chiropractic 10.0%, psychiatry 8.2%, family practice 7.7%.
- **Caution:** when markup is the main reason, it is always a *lower*-than-typical markup. The model learned an association, not a sign of misconduct. Reasons tell an investigator **where to look**, not what was done wrong.

## 7. Limitations

- **Labels measure enforcement, not fraud.** LEIE records administrative exclusions under different statutory categories, with enforcement and matching selection effects. Results measure retrieval of **OIG-excluded providers**. Exclusion is not equivalent to confirmed billing fraud, so observed exclusion precision is not automatically a lower bound on fraud precision.
- **Very few positives** (85 train, 51 test). Differences smaller than about 0.08–0.10 AUC or about 0.10 recall cannot be resolved, which is why the top-K comparisons are inconclusive. Peer-group metrics are not reported.
- **Excluded providers wind down before exclusion.** Many test positives had already cut their billing by 2024 (payments down ~44% from 2022 for those billing in both years; PR #13 review), so a single feature year sees them at a weak moment.
- **One test window.** The CIs ignore temporal drift.
- **No improvement at the very top of the list,** which is where investigators work. The model is better at triage across the whole population than at picking the next 100 cases.
- **Supervised model on 85 positives:** it was chosen by train-year CV among 4 candidates before the original test evaluation, but its CV spread (± 0.044) shows how unstable such small-sample models are.
- **Scope cuts:** no procedure-level (HCPCS) features, no name matching, no NPPES.

## 8. Next steps (beyond the MVP)

- **Conformal outlier p-values with FDR control** (Bates et al. 2023) for an unsupervised, error-controlled watch list, calibrated within one year.
- **Multi-year trajectories:** change in billing from year *t−2* to *t*, designed on train only, given the wind-down effect.
- **HCPCS-level features** (E&M upcoding ratio, code concentration) from *by Provider & Service*.
- **Part B drug billing in a usable form:** a "bills drugs" flag, or the drug share among drug-billing providers.
- **More test windows** (rolling years) for more positives and tighter CIs.
- **A pilot with investigators.** Their verdicts would be the first real labels, and they enable the production metrics (confirmed rate, cost per confirmed case).

## Reproducibility

```bash
python -m pip install -r requirements.txt
python run.py                  # download through evaluation, SHAP and figures
python -m pytest -q
# Optional: reproduce the separately labelled exploratory analyses
python run.py --only posthoc
# Resume after an interruption, or inspect the commands
python run.py --from leakage
python run.py --dry-run
```

- **Data versions:** CMS Part B CY2022/CY2024 bulk CSVs and LEIE November 2026 release (84,224 rows, max EXCLDATE 2026-11-19), with SHA-256 values in `data/raw/manifest.json`. A clean download of the mutable LEIE URL may differ from this snapshot; capping dates alone does not recover deleted or reinstated historical records. Exact reproduction requires the recorded source files and hashes.
- **Manual evidence:** D4 is separate from the automated pipeline. Run `python -m src.data.quality sample`, have the worksheet reviewed, then run `python -m src.data.quality report`. Never substitute automatic name suggestions for human verdicts.
- **Evaluation gate:** direct evaluation and figure commands reject a missing, failed or stale E4 audit. Audit fingerprints bind the processed data, labels, config and model code.
- **Environment:** dependencies are in `requirements.txt`; outputs can vary across library versions. SHAP refitting checks saved predictions before writing reasons.
