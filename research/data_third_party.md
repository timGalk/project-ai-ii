# R3: Third-Party Sources Audit — OpenMedicare, Kaggle & GitHub Reference

Status: **complete, 5 Dec 2026** (Owner: Jakub). Audited directly against live pages, file headers, and downloaded data samples (`openmedicare.us`, `kaggle.com/datasets/nudratabbas/healthcare-fraud-detection-dataset`, and `github.com/venomez-viper/Healthcare-Fraud-Analytics`). Reproduction scripts: [fetch_validation_data.py](scripts/r1_r3/fetch_validation_data.py) and [validate_r3_third_party.py](scripts/r1_r3/validate_r3_third_party.py).

---

## Summary Verdicts

| Source | Provenance | Licence | Leakage / Validity Risk | **Decision** |
|---|---|---|---|---|
| **[OpenMedicare](https://www.openmedicare.us/downloads)** (`TheDataProject.ai`) | Aggregated from public CMS Part B *by Provider & Service* (`2014–2023`, ~96M–105M rows) + OIG LEIE / DOJ | **CC BY 4.0** (attribution required) | **HIGH (Fatal if ingested):** Pre-computed features pool `2014–2023` into one cross-year aggregate (no CY2024; leaks 2023 into CY2022 train), peer z-scores are fit unsplit, and ML v2 scores are supervised RF predictions trained on `2,198` LEIE/DOJ fraud labels | **Reference only** *(Do **not** ingest files or features; domain feature formulas may inspire `M3`)* |
| **[Kaggle Healthcare Fraud Dataset](https://www.kaggle.com/datasets/nudratabbas/healthcare-fraud-detection-dataset)** (`nudratabbas`) | **100% synthetic** RNG-generated tabular claims (`10,000` rows × `20` cols, `300` fake providers `P0001`–`P0300`) | **CC0 1.0** (Public Domain) | **INVALID DATA:** Zero real Medicare claims, **no NPI column**, exact coin-flip / uniform synthetic distributions, synthetic `Is_Fraud` flag (`8.29%`) | **Drop** |
| **[GitHub Healthcare-Fraud-Analytics](https://github.com/venomez-viper/Healthcare-Fraud-Analytics)** (`venomez-viper`) | Student/portfolio repo by Akash & Shruti Pingle using CMS Part B `2019–2023` + LEIE (`473` fraud NPIs) | **None (`license: null`)** — all rights reserved by default | **HIGH if copied:** Computes peer stats on full panel before splitting, uses random split + single current LEIE snapshot, tunes fusion weights on test (documented in R6) | **Reference only** *(Ideas & lessons in R6 only; copy zero code or artifacts)* |

---

## 1. OpenMedicare (`openmedicare.us/downloads`) — Detailed Audit

- **Provenance & files inspected:** Independent data-journalism site built by *TheDataProject.ai*. Hosts 19 JSON + 4 CSV summary files (~50+ MB total) built from CMS Part B *by Provider and Service* (`2014–2023`) cross-referenced with OIG LEIE and DOJ fraud enforcement records. We downloaded and inspected headers/samples of all 23 linked files, including `fraud-features.json`, `ml-v2-results.json`, `watchlist.json`, `upcoding.json`, and `markup-analysis.json`.
- **Licence:** Explicitly licensed under **Creative Commons Attribution 4.0 (`CC BY 4.0`)** on `/downloads` (*"All data is sourced from public CMS records (2014–2023). Licensed under CC BY 4.0. Please cite OpenMedicare when using our datasets."*). Legally usable with attribution, **unlike** unlicensed repos.
- **Why we MUST NOT ingest OpenMedicare files or features (`PLAN §7`: "Use OpenMedicare features = NO"):**
  1. **Direct label leakage (`E4 B1/B2`):** `ml-v2-results.json` (`"model_version": "2.0", "trained_on": 2198, "auc_score": 0.8298, "total_scored": 1719625`) and `watchlist.json` (`500` flagged providers) output `fraud_probability` and `risk_rank` from a supervised Random Forest trained directly on `2,198` LEIE/DOJ positives across the pooled dataset. Using any score, flag, or rank from OpenMedicare leaks the evaluation target directly into `X_COLS`.
  2. **Pooled-decade temporal leakage (`E4 A3/A4`) & missing test year:** Inspecting `fraud-features.json` shows **1 row per `npi` pooled across 2014–2023** (`total_payments`, `total_services`, `markup_ratio`, `specialty_zscore`, `code_concentration`, `upcode_ratio`, `covid_share_pct`, `wound_share_pct`, `drug_share_pct`, `services_per_day`) with **no `year` key** and **no CY2024 coverage**. Joining `fraud-features.json` onto our CY2022 train split leaks CY2023 future billing (`E4 A3`) and fits `specialty_zscore` across pooled years (`E4 B2`), while leaving CY2024 (`test`) unscorable or stale.
- **What IS valuable as `reference only` (for Timur's `M3` feature design):**
  OpenMedicare's domain feature definitions are transparent, clinically grounded, and 100% reproducible from our own raw CMS Part B *by Provider* + *by Provider & Service* CSVs strictly per `(NPI, year)`:
  - **Markup ratio:** `Tot_Sbmtd_Chrg / Tot_Mdcr_Alowd_Amt` (or `/ Tot_Mdcr_Pymt_Amt`).
  - **HCPCS concentration (HHI / top-1 code share):** $\sum_c s_c^2$ where $s_c$ is procedure $c$'s share of a provider's annual Medicare payments in *by Provider & Service*.
  - **E&M upcoding ratio:** `Srvcs(99214 + 99215) / Srvcs(99211..99215)` within *by Provider & Service*.
  - **High-risk category shares:** Share of payments in Part B drugs (`Drug_Mdcr_Pymt_Amt / Tot_Mdcr_Pymt_Amt`), wound care / skin substitutes (`Q41xx`), or clinical lab/diagnostic codes, normalized within specialty (`Rndrng_Prvdr_Type`) on `train` only.

---

## 2. Kaggle Dataset (`nudratabbas/healthcare-fraud-detection-dataset`) — Detailed Audit

- **Empirical inspection:** Downloaded the full archive (`kaggle_download.bin` → `healthcare_fraud_detection.csv`, **10,000 rows × 20 columns**). `fetch_validation_data.py` downloads it **only to reproduce this audit**; it is never an input to the pipeline, and nothing downstream should read it.
- **Licence:** `CC0: Public Domain` (verified from page JSON-LD metadata).
- **Proof that the dataset is 100% synthetic (`synthetic? = YES`):**
  1. **Synthetic IDs, no NPI:** `Provider_ID` takes sequential synthetic strings `P0001`..`P0300` (`300` unique providers, ~33 claims each) and `Claim_ID` is `C0000000`..`C0009999`. There is **no NPI, UPIN, HCPCS modifier, or state-real provider entity** — it cannot be joined to CMS, LEIE, or NPPES.
  2. **Uniform random-number-generator (RNG) marginals:**
     - `Patient_Gender`: `Female = 5,001`, `Male = 4,999` (exact `Bernoulli(0.5)`).
     - `Diagnosis_Code`: only `10` ICD-10 strings (`M54.5`, `E78.5`, `E11.9`, `I25.10`, `N39.0`, ...), each occurring `~1,000` times (`Uniform` over 10 codes).
     - `Procedure_Code`: only `9` integer CPT codes (`36415`..`99214`).
     - `Insurance_Type`: `Medicare = 2,425`, `Medicaid = 2,419`, `Private = 2,405`, `Self-Pay = 2,401` (`Uniform` over 4 payers) + **exact `350` (`3.50%`) randomly injected `NaN`s** — the exact same `350` null count injected into `Provider_Specialty`!
     - `Patient_Age`: integers `1..95` (`mean = 49.76`, non-Medicare pediatric/adult uniform mix).
     - `Days_Between_Service_and_Claim`: integers `0..29` (`mean = 14.41`, `std = 8.49`, matching discrete `Uniform(0, 29)` theoretical `mean = 14.50`, `std = 8.65`).
     - `Is_Fraud`: synthetic binary target (`mean = 8.29%`, ~1,200× higher than real Medicare Part B LEIE annual base rate of `0.004%–0.007%`).
- **Decision:** **Drop** completely. Do not use it in the pipeline (beyond the one-off audit download above), cite it as empirical support, or test methods on it.

---

## 3. GitHub Reference (`venomez-viper/Healthcare-Fraud-Analytics`) — Detailed Audit

- Listed alongside OpenMedicare and Kaggle in `PLAN.md` §5 ("Reference").
- **Licence check via GitHub API:** `"license": null` (no `LICENSE` file in repository). Under standard copyright rules, **no code may be copied** from this repo.
- **Methodology & leakage check (cross-referencing Nazarii's R6):** Uses real CMS Part B (`2019–2023`) + LEIE, which makes its high-level architecture (NPI-grouped assertions, solo-feature AUC leakage probe) a helpful conceptual reference, **but** its data pipeline computes peer z-scores on the full panel prior to train/test splitting, uses a pooled random split rather than out-of-time evaluation, labels post-exclusion / non-fraud rows as `0`, and selects ensemble weights on the test set.
- **Decision:** **Reference only** (design lessons already extracted in `research/evaluation_methods.md`; zero code or data reuse).
