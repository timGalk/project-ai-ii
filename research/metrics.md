# Which evaluation metrics are valid? (input for M1)

29 Nov 2026 · research note for the team (Timur, Nazarii). Proposal, not locked.

## The problem in one line

We have **51 test positives among ~1.3M providers** (base rate ≈ 0.004%), and they are **positive-unlabelled (PU)**. LEIE gives us *some* fraudsters, and everyone else is "unlabelled", not "clean". So a metric has to survive two things:

1. **Weak labels.** Hidden fraud sits among the unlabelled providers. Does the metric still rank models correctly?
2. **Very few positives.** Does one extra hit swing the metric?

## Key findings

- **Under "SCAR", rankings of models are preserved.** SCAR means LEIE catches fraud *selected completely at random*. If that holds:
  - ROC-AUC on PU labels is an increasing function of the true AUC, so comparing models by AUC is valid (Jain, White & Radivojac 2017; Menon et al. 2015).
  - Recall@K is unbiased.
  - Precision@K and AP are scaled down by an unknown constant, so their absolute values mean nothing, but model-vs-model comparison still works. Lift@K is unbiased because the constant cancels.
- **SCAR is probably false.** Prosecutors catch large or blatant cases, the "selected at random" assumption is broken (SAR; Bekker et al. 2019). Every metric then rewards resembling *enforcement*, which especially favours the "rank by total payment" baseline. **We must word results as "retrieves OIG-excluded providers", not "detects fraud".**
- **Small K is noise.** A random list expects 51 × 1000 / 1.3M ≈ **0.04 hits at K = 1000**. At K = 100, one hit gives lift ≈ 255 and zero hits give 0.
- **Metrics that use every positive are the most stable.** ROC-AUC equals the *mean percentile rank of the 51 positives*, and its SE is about **0.04** (Hanley–McNeil with negatives → ∞, at AUC 0.7–0.8). Recall@1% has an SE of about 0.05 at a recall of 0.2.
- **AP / PR-AUC is heavy-tailed.** A few top-ranked positives dominate it, and its CIs are unreliable (Boyd et al. 2013). Don't make it a headline.
- **Prior Medicare/LEIE papers are not comparable.** They report AUC around 0.88 (Bauder & Khoshgoftaar 2018), but use random cross-validation over provider-procedure rows with labels during the exclusion period. That is likely leakage, and none use an out-of-time PU split.

## Metric table

| Metric | Valid under weak PU labels? | Stable with 51 positives? | Use as |
|---|---|---|---|
| **ROC-AUC = mean positive percentile** | Yes (under SCAR) | Yes, SE ≈ 0.04 | **Primary** |
| **Recall vs % of providers reviewed** (curve) | Yes | Yes | **Primary plot** |
| **Recall@1%** | Yes | Moderate, SE ≈ 0.05 | **Primary (operational)** |
| Recall@5% | Yes | Better, but lift capped at 20× | Secondary (stability check) |
| Lift@1% / 5% | Yes (in expectation) | Same as recall | Secondary (= Recall@K ÷ K-fraction) |
| Standardised pAUC, FPR ≤ 5% | Yes | Moderate | Secondary |
| Recall vs % of **payments** reviewed | Yes | Moderate | Secondary (exposes the payment baseline) |
| AP / PR-AUC | Model ranking only | No (heavy-tailed) | Secondary, flagged unstable |
| Recall/Precision/Lift @100/500/1000 | In theory | **No** (0–2 hits) | Raw hit counts only |
| Precision@K as an absolute number | Biased by an unknown factor | Poor | Drop |
| Per-peer-group metrics | Yes | **No** (0–3 positives/group) | Descriptive only |

## Recommended metric set

1. **Headline:** **ROC-AUC** and **Recall@1%** for the model and each baseline, with 95% CIs (stratified bootstrap, 10,000 resamples).
2. **Model vs baseline:** a **paired bootstrap** CI for the *difference* (ΔAUC, ΔRecall@1%). Use the same resample for both rankings, and resample positives and unlabelled separately.
   - Also run a **Wilcoxon signed-rank** test on the 51 paired percentile ranks.
   - DeLong for ΔAUC as a cross-check.
3. **Secondary:**
   - Recall@5%, Lift@1%/5%, and pAUC (FPR ≤ 5%).
   - AP, flagged as unstable.
   - Raw hit counts at K = 100/500/1000.
   - Recall curves against the share of providers and of payments reviewed.
4. **Robustness:**
   - Repeat the headline numbers on the sensitivity label set (59 positives) and on all exclusion types (153).
   - Report peer groups descriptively.
5. **Pre-register** AUC + Recall@1% as primary *before* scoring the test set. Many K values × label sets × baselines invite cherry-picking.

**On K = 5%:** add it as a stability check, not as the headline. 5% is about 65k providers, which is beyond investigator capacity, and its lift ceiling is 20×. The recall curve makes the choice of K less critical anyway.

## Caveats to state in the final report

- Results measure the retrieval of **OIG-excluded** providers. SCAR is likely violated.
- Absolute precision is a **lower bound**, because hidden fraud sits in the unlabelled set.
- With 51 positives we can't detect a ΔAUC below roughly 0.08–0.10 or a ΔRecall below roughly 0.10. Paired tests help somewhat.
- There is one test window, and the CIs ignore temporal drift.

## What changes in code (E1 / E5, Nazarii)

- Add `roc_auc` / `positive_percentiles`.
- Add a recall-curve helper (by providers and by payment share).
- Add a paired bootstrap for differences.
- Add a Wilcoxon test.
- Set `DEFAULT_KS` to `(0.01, 0.05)`, keeping 100/500/1000 for hit counts only.

## Sources

- Jain, White, Radivojac 2017, *Recovering true classifier performance in PU learning*: https://arxiv.org/abs/1702.00518
- Menon et al. 2015, *Learning from corrupted binary labels*: https://proceedings.mlr.press/v37/menon15.html
- Claesen et al. 2015, PU performance bounds (full text not read): https://arxiv.org/abs/1504.06837
- Bekker, Robberechts, Davis 2019, beyond SCAR: https://arxiv.org/abs/1809.03207
- Bauder & Khoshgoftaar 2018 (FLAIRS): https://cdn.aaai.org/ocs/17617/17617-77660-1-PB.pdf
- Herland, Khoshgoftaar, Bauder 2018 (summary only): https://journalofbigdata.springeropen.com/articles/10.1186/s40537-018-0138-3
- Johnson & Khoshgoftaar 2019: https://journalofbigdata.springeropen.com/articles/10.1186/s40537-019-0225-0
- Hancock & Khoshgoftaar 2023 (abstract only): https://journalofbigdata.springeropen.com/articles/10.1186/s40537-023-00724-5
- McDermott et al. 2024, *A closer look at AUROC and AUPRC under class imbalance*: https://arxiv.org/abs/2401.06091
- Boyd, Eng, Page 2013, *Area under the precision-recall curve: point estimates and confidence intervals*: https://link.springer.com/chapter/10.1007/978-3-642-40994-3_29
- Hanley & McNeil 1982, AUC standard error: https://doi.org/10.1148/radiology.143.1.7063747
- DeLong et al. 1988, comparing correlated AUCs: https://www.semanticscholar.org/paper/e0c706402cf6cc205a0980ee047de9fc710c6aee
- Mende & Koschke 2010, effort-aware evaluation (full text not read): https://www.semanticscholar.org/paper/6853973aa0db041566c5bd6322a70f2e6e2a05d5

SEs are our own calculations. The point about Lift cancelling under SCAR is derived, not quoted.
