# Healthcare Fraud Risk Ranking: Report

**Team:** Timur Halkin (lead) · Jakub Gruszka (data) · Nazarii Zavhorodnii (evaluation)
**Context:** AI2 lab · **Date:** 10 Dec 2026 · **Code:** this repository (`python run.py` reproduces every number)

> **Status: skeleton.** Sections 1–4 and 7 describe what was decided and built. Every `TODO(<task>)` marks a number or table that comes from that task's output; fill it from the named file, never by hand. Delete this note before hand-in.

---

## Summary

We rank ~1.3M Medicare Part B providers by billing-fraud risk using only public CMS data. Confirmed fraud labels barely exist, so we don't train a yes/no classifier. Each provider is scored by how far it bills **above its specialty peers** on five per-unit measures, and every score comes with its top-3 reasons. We evaluate out of time: the model is fitted on 2022 billing and tested on 2024 billing against providers excluded by the HHS-OIG in 2025–2026.

**Headline result:** TODO(E5): AUC = … [95% CI …], Recall@1% = … [CI …], compared with … for "rank by total payment". One sentence on whether the model beats the baselines.

---

## 1. Problem

- Billing fraud (overbilling, services never provided) is costly. The 2025 US national takedown alone alleged $14.6B in intended loss across 324 defendants ([DOJ](https://www.justice.gov/opa/pr/national-health-care-fraud-takedown-results-324-defendants-charged-connection-over-146)).
- Investigator time is limited, so the useful output is a **priority list**: who to look at first, and why.
- There are almost no confirmed fraud labels. The closest public signal is the OIG exclusion list (LEIE). It is a **weak, positive-only** label: an excluded provider is a positive, but everyone else is *unlabelled*, not "clean".

## 2. Data

| Source | Use | Years / size |
|---|---|---|
| CMS Medicare Physician & Other Practitioners, *by Provider* | Features, peer groups | CY2022 (train), CY2024 (test); ~1.23M / ~1.30M providers |
| HHS-OIG LEIE (`UPDATED.csv` + monthly reinstatement files 2501–2610) | Labels | Exclusions up to the 2026-10-20 cutoff |

- **Suppression:** providers with fewer than 11 beneficiaries are not in the CMS file. Suppressed sub-counts stay missing and are never imputed as 0 (`research/data_cms.md`).
- **Matching** is on exact NPI only. In 2021–2026, 99% of excluded physicians already carry an NPI in LEIE. The excluded people without one are mostly non-billing staff, so name matching would add only about 0–5 positives (`research/data_leie_nppes.md`).
- **Not used:** NPPES, the HCPCS-level *by Provider & Service* file, and third-party datasets. OpenMedicare is reference only (it pools years and was trained on LEIE), and the Kaggle set is synthetic (`research/data_third_party.md`).
- **Data-quality gate (D4):** TODO(D4): match precision on 50 hand-checked matches = …%; feature coverage = …% of providers / …% of payments (`reports/data_quality.md`).

## 3. Labels and split

- **Positive:** a provider billing Part B in the feature year whose LEIE exclusion falls in the label window, with a fraud-related exclusion type: `1128a1, 1128a3, 1128b1, 1128b7, 1128aa` (`research/evaluation_labels.md`). License revocations, patient abuse and loan defaults are not counted. `1128aa` is kept, but its meaning is not confirmed by OIG.
- **Split (out of time):**

| Split | Features | Label window | Providers | Positives | Base rate |
|---|---|---|---:|---:|---:|
| Train | CY2022 | 2023-01-01 → 2024-12-31 | TODO(E2) | TODO(E2) (research estimate: 83) | TODO(E2) |
| Test | CY2024 | 2025-01-01 → 2026-10-20 | TODO(E2) | TODO(E2) (research estimate: 51) | TODO(E2) |

- **No leakage:** the model uses only CY2022 data; test labels start after the last feature day; providers excluded before their label window are dropped. The checklist in `reports/leakage_checklist.md` was run before any test number was looked at. TODO(E4): result (`reports/leakage.md`).

## 4. Method

**Features (M3, `src/features/build.py`).** Five per-unit measures per provider-year. Volume is deliberately left out so the score is not just "expensive = risky":

| Feature | Definition |
|---|---|
| `srvcs_per_bene` | services per beneficiary |
| `stdzd_pymt_per_bene` | standardised Medicare payment per beneficiary (geography-adjusted) |
| `stdzd_pymt_per_srvc` | standardised payment per service |
| `markup` | submitted charges / Medicare allowed amount |
| `risk_adj_pymt_per_bene` | standardised payment per beneficiary / average HCC risk score |

M3 also computes the share of payment for Part B drugs, but the model leaves it out. 76% of providers bill no drugs, so peers show no spread in most specialties. Where there is spread, it is tiny, and this one feature would dominate the scores (D2 check on real CY2022 data).

**Model (M4, `src/model/peer_z.py`).**
- **Peer comparison:** each feature (log-scaled for ratios) is compared with the provider's **specialty peers** using a robust z-score, `(x − median) / (1.4826 · MAD)`, fitted on **CY2022 only**.
- **Fallback:** specialties with fewer than 30 train providers, or new in 2024, fall back to a national comparison by entity type, and then to everyone.
- **Score:** `mean(clip(z, 0, 10))`. Only billing *above* peers counts, and the cap stops one extreme feature from dominating.
- **Why this method:** it needs no labels (there are too few for supervised or PU learning), it is robust to heavy tails, and each part can be explained (`research/evaluation_methods.md`).

**Reasons (M5).** The score is a sum of per-feature terms, so each term is that feature's exact share of the score (its SHAP value). A provider's top-3 reasons are its three largest terms.

**Baselines (E3).** Random (5 seeds), rank by total Medicare payment, and a simple peer z-score on total payment. Isolation Forest (5 seeds) is a sanity check, not a competitor.

## 5. Evaluation design

Fixed before scoring the test set (`research/metrics.md`, PLAN §6):

- **Primary:** ROC-AUC (= the mean percentile rank of the positives) and Recall@1%, each with a 95% bootstrap CI.
- **Model vs. baseline:** a paired bootstrap of the difference, plus a Wilcoxon test on the positives' paired ranks.
- **Secondary:** Recall@5%, Lift, recall curves (by share of providers and by share of payments reviewed), and AP (marked unstable). Hits at 100/500/1000 are reported as counts only.
- **Robustness:** the sensitivity label set, the small-practice share of the top 1%, and the Spearman correlation of each score with total payment.

## 6. Results

### 6.1 Main comparison (test: CY2024 → exclusions 2025-01 to 2026-10)

TODO(E5): table from `reports/evaluation.md`.

| Ranking | AUC [95% CI] | Recall@1% [95% CI] | Recall@5% | Hits @100 / 500 / 1000 |
|---|---|---|---|---|
| Peer z-score (ours) | | | | |
| Total payment | | | | |
| Peer z on payment | | | | |
| Random (mean of 5) | | | | |
| Isolation Forest (check) | | | | |

**Paired differences (ours − baseline):** TODO(E5): ΔAUC [CI], ΔRecall@1% [CI], Wilcoxon p, for each baseline.

### 6.2 Recall curves
TODO(E5): figure of recall vs. % of providers reviewed and vs. % of payments reviewed (`reports/figures/`).

### 6.3 Robustness
TODO(E5): the same primary metrics on the sensitivity label set; the small-practice share of the top 1%; the Spearman correlation with total payment; the share of test providers scored with fallback peers (`peer_level`).

### 6.4 What the top of the list looks like
TODO(M5): 3–5 **de-identified** examples from the top 1% (specialty, state, score, top-3 reasons in words). **No names or NPIs in this report.** Plus the most common reasons across the top 1%.

## 7. Limitations

- **Labels measure enforcement, not fraud.** LEIE lists providers who were *caught*, probably the large or blatant cases. Results show how well we retrieve **OIG-excluded providers**, not how much fraud we detect. Absolute precision is only a lower bound, because hidden fraud sits among the unlabelled providers.
- **Very few positives** (TODO(E2): n in test). With about 50 positives, differences smaller than about 0.08–0.10 AUC or about 0.10 recall cannot be detected, and peer-group metrics are descriptive only.
- **One test window**, and the CIs ignore temporal drift. Exclusions often follow the billing by years, so some 2025–26 positives were active well before 2024.
- **Unsupervised score:** "above peers" can be legitimate (sub-specialty, case mix). The reasons exist so a person checks before acting.
- **Scope cuts:** no procedure-level (HCPCS) features, no name matching, no NPPES. These are the most promising next steps.

## 8. Next steps (beyond the MVP)

- HCPCS-level features (E&M upcoding ratio, code concentration) from *by Provider & Service*.
- Part B drug billing in a usable form: a "bills drugs" flag, or the drug share among drug-billing providers only.
- More test windows (rolling years) for more positives and tighter CIs.
- A pilot with investigators. Their verdicts would be the first real labels, and they enable the production metrics (confirmed rate, cost per confirmed case).

## Reproducibility

```bash
pip install -r requirements.txt
python run.py          # D5: download → clean → match → labels → features → score → evaluate
pytest -q
```

TODO(D5): confirm the command and runtime; list the data versions from `data/raw/manifest.json` (file SHA-256, LEIE `max(EXCLDATE)`).
