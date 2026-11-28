# R6 Methods scan: peer z-score vs Isolation Forest vs PU learning

R6, 26 Nov 2026. This feeds §Methods. Which LEIE exclusion types count as fraud is covered in §Labels (R4).

**Recommendation: make a composite robust peer z-score the MVP ranker.**

**How it scores**
- Median/MAD within specialty, fitted on train only, minimum 30 peers per group.
- Upper tail only, over per-unit features. Volume is not a feature.
- Each flagged provider is explained by its leading deviation.

**Why**
- It needs no labels, so every sparse LEIE positive goes to evaluation. Evaluation, not training, is the bottleneck.
- It is the most stable of the three methods.
- It explains itself to investigators.
- It is already built.

**What it has to beat**
- The E3 baselines: random, total payment, and *single-column* peer z (E3 `baselines.py`).
- Any M4 model then has to beat the MVP.

**PU learning** is a gated upgrade (gate below). **Isolation Forest (IF)** is only a sanity check.

| | Peer robust z (composite) | Isolation Forest | PU learning (bagged trees, [Mordelet & Vert 2014](https://doi.org/10.1016/j.patrec.2013.06.010)) |
|---|---|---|---|
| Labels to train | None | None | All. A tiny pool gets split between train and test. |
| Data needs | Specialty, ≥30 peers per group, per-unit Part B features | Same features. Without peer-normalised inputs it learns "different specialty". | A few hundred training positives. Assumes SCAR ([Elkan & Noto 2008](https://doi.org/10.1145/1401890.1401920)), i.e. positives are a random sample of fraud. LEIE breaks this: caught cases only, and reinstated providers drop out. |
| Pilot (`results/comparison.json`, Dermatology 2024) | Top-2% Jaccard across refits 0.97 | 0.73–0.79. 61/76 of its top-2% are also in the peer top-2%. | Can't train: 0 LEIE matches |
| Reference repo | Specialty top-5% `pay_per_bene` has 4.5x fraud lift | No labels: 32% of fraud in top 10%, ROC 0.68. Fusing it with the model adds nothing (best weight 0). | Recall@1% 0.273±0.036 → 0.290±0.037 (5 seeds, 473 positives). Gain is <1 SD; 4/5 paired wins. |
| Explainability | Built in ("services/bene 4 MAD above peers"). No SHAP needed. | SHAP `TreeExplainer` runs (verified on toy data, shap 0.54.1), but it explains path length, not a reason. | SHAP fits trees, but has to be averaged over ~15 bags |
| "Expensive = risky" | Measured below: you trade a small-practice skew for a payment correlation | Same 75% small-practice skew as the pilot peer score | Learns whatever separates *caught* providers |
| Effort to 10 Dec | Hours (in `experiment.py`) | Hours, adds little | Days, and blocked on D3 |

## Measured on the pilot: what drives the "small practice" skew

These are top-2% results on the 3,785 held-out providers. "≤Q1" means at or below the training 25th percentile of beneficiaries, which by definition holds about 25% of providers. My replica of the pilot score reproduces its 0.75.

| Peer-score variant | ≤Q1 share of top-2% | Spearman with total payment |
|---|---|---|
| Pilot: two-sided \|z\|, all 7 features | 0.75 | −0.06 |
| Two-sided, volume (`log_beneficiaries`, `log_hcpcs`) dropped | 0.50 | −0.00 |
| **Upper tail, volume dropped (MVP)** | **0.28** | **+0.23** |
| Same, plus a hard floor of benes > Q1 | 0.00 | +0.45 |
| Total-payment baseline | 0.00 | +1.00 |

- **Volume features are not the main cause.** They lead only 4 of the pilot's 75 top-2% explanations (`results/rankings.csv`); `beneficiary_risk` leads 28. The skew comes mostly from two-sided scoring: being *low* on per-unit ratios counted as anomalous.
- **A hard floor moves the problem to "expensive = risky"** (ρ = 0.45). Prefer the upper tail and use shrinkage instead of a floor.
- **Report both columns of this table for every ranking.**

## Reference repo: copy and avoid

The repo is [venomez-viper/Healthcare-Fraud-Analytics](https://github.com/venomez-viper/Healthcare-Fraud-Analytics). Per its README it uses CMS Part B 2019–2023 plus LEIE, giving 6.0M provider-years with 473 fraud NPIs. We have not reproduced this.

**Copy:**
- An NPI-grouped split with an assertion, and undersampling on train only ([`src/train_model.py`](https://github.com/venomez-viper/Healthcare-Fraud-Analytics/blob/main/src/train_model.py)).
- Top-k recall/precision as the headline metric, reported as mean±SD over seeds ([Bauder & Khoshgoftaar 2019](https://doi.org/10.1186/s40537-019-0181-8)).
- A solo-feature-AUC leakage probe. It caught `traj_years` reaching AUC 0.72 from panel position alone ([`src/diag_temporal_leakage.py`](https://github.com/venomez-viper/Healthcare-Fraud-Analytics/blob/main/src/diag_temporal_leakage.py)). Add it to E4.
- Peer groups by specialty×year with `MIN_PEER_GROUP=30`.

**Avoid:**
1. **Peer stats computed on the full panel before the split** ([`src/build_features.py`](https://github.com/venomez-viper/Healthcare-Fraud-Analytics/blob/main/src/build_features.py)). Fit them on train only, as the pilot does.
2. **A random split over pooled years with no out-of-time test.** It also labels the partial exclusion-year billing as positive ([`src/build_dataset.py`](https://github.com/venomez-viper/Healthcare-Fraud-Analytics/blob/main/src/build_dataset.py)).
3. **Labels from one current LEIE snapshot.** Reinstated providers are gone, which is survivorship bias.
4. **Known-excluded rows labelled 0 instead of dropped.** This covers post-exclusion years and non-fraud exclusion types.
5. **The fusion weight picked as the max on the test set** ([`src/train_anomaly.py`](https://github.com/venomez-viper/Healthcare-Fraud-Analytics/blob/main/src/train_anomaly.py)).
6. **No random or total-payment baseline,** so "ROC 0.81" can't be told apart from "rank by spend".

## How many positives PU needs (rough estimate)

**Evaluation**
- The standard error of recall@K is √(r(1−r)/n). At r≈0.3 it is 0.065 with 50 held-out positives and 0.046 with 100.
- So ~100 positives only reads recall to ±0.05 at **1 SE** (the 95% CI is still about ±0.09). A ±0.05 **95%** CI needs about 0.21·(1.96/0.05)² ≈ **320** held-out positives.

**Training**
- Training needs a few hundred more positives on top of that. That is 10–20 events per feature ([Peduzzi et al. 1996](https://doi.org/10.1016/S0895-4356(96)00236-3); a loose heuristic for trees) across 10–20 features.
- So PU is meaningful only at **roughly ≥300–400 matched positives**.

**Supply**
- `data/leie_snapshot.csv` has 4,389 usable-NPI fraud-type NPIs (1128a1/a3/b1/b7/b8), about 225–440 per exclusion year over 2017–2026.
- Across *all* usable rows, the largest `GENERAL` groups are licensed health-service professionals (3,551) and physicians (3,135). Many of those likely never bill Part B as rendering providers (**unverified for the fraud subset**).
- One national feature year will plausibly yield a few hundred or fewer (**unverified, pending D3**). The reference repo needed 5 national years to reach 473.
- Dermatology had 0, so evaluation must pool positives across peer groups.

**Gate for PU:** ≥~300 positives after D3, *and* ≥~100 of them still in the out-of-time test set.

_Ablation script: `research/scripts/r6/abl.py`._
