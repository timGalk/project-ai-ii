# Data research (R1 · R2 · R3) — summary

Owner: Jakub. 5 Dec 2026. Concise 1-page summary for **M1**; full empirical tables, UUIDs, schemas and benchmark logs live in the linked companion files and `research/scripts/r1_r3/`.

## §CMS (R1)
Full: [data_cms.md](data_cms.md)

- **Years available:** Both Part B *by Provider* (`~1.0–1.3M` rows/yr) and *by Provider & Service* (`~9.3–10.1M` rows/yr) cover **CY2013–CY2024**; **no CY2025 file exists yet** (2024 modified `2026-05-21`).
- **Years to use (confirms R5):** **CY2022** (`train`: `1,230,293` providers, `462.2 MB` CSV; service: `9,755,427` rows, `2,924.7 MB` CSV) and **CY2024** (`test`: `1,296,739` providers, `485.2 MB` CSV, canonical UUID `8889d81e-2ee7-448f-8713-f071038289b5`; service: `9,781,673` rows, `3,099.7 MB` CSV, UUID `92396110-2aed-4d63-a6a2-5d6207d46a29`). Total raw = **~7.0 GB CSV** (`~0.9 GB` Parquet before HCPCS aggregation).
- **Schema & cross-year gotchas:**
  - *by Provider* went from **56 cols (2013–2016)** to **81 cols (2017–2024)** (25 CCW `Bene_CC_*` cols added in 2017; **0 changes across 2017–2024**). *by Provider & Service* has the **exact same 28 cols across 2013–2024**.
  - **Casing shift:** Older files store names/cities in `ALL CAPS`; CY2024 uses `Title Case` → `.strip().upper()` all text fields in `D2`.
  - **New CY2024 specialties:** `Licensed Professional Counselor` and `Marriage and Family Therapist` joined Medicare Part B on 1 Jan 2024 (`0` rows in CY2022) → train-fitted peer z-scores (`M3`/`M4`) need an `Ent_Cd` national fallback when train peer count `<30`.
- **Suppression rule (`<11` benes):** Providers with `<11` total Part B beneficiaries are omitted from *by Provider* (`min(Tot_Benes) == 11`, **0% missing** on all `Tot_*`, `Bene_Avg_Age`, `Bene_Avg_Risk_Scre`; **100% NPI Luhn pass**). In *by Provider & Service*, `(NPI, HCPCS, Place_Of_Srvc)` cells with `<11` benes are omitted, so service rows under-sum provider totals. In *by Provider*, `Drug_*` and `Med_*` are blanked (`*` and `#` counter-suppression) on **11.8%** of rows; demographic/CCW sub-counts are **11%–81% blank** → keep a `drug_suppressed` flag, never impute `*`/`#` as `0`, and drop noisy demographic/CCW columns.
- **Access & named column list:** Use **direct bulk CSV downloads** (`1` stream vs `260` / `1,957` API pages), streaming *by Provider & Service* into Parquet. Retain **33 columns** from *by Provider* (`Rndrng_NPI`, `Rndrng_Prvdr_Last_Org_Name`, `First_Name`, `MI`, `Crdntls`, `Ent_Cd`, `St1`, `City`, `State_Abrvtn`, `State_FIPS`, `Zip5`, `Cntry`, `RUCA`, `Type`, `Mdcr_Prtcptg_Ind`, `Tot_HCPCS_Cds`, `Tot_Benes`, `Tot_Srvcs`, `Tot_Sbmtd_Chrg`, `Tot_Mdcr_Alowd_Amt`, `Tot_Mdcr_Pymt_Amt`, `Tot_Mdcr_Stdzd_Amt`, `Drug_Sprsn_Ind`, `Drug_Tot_HCPCS_Cds`, `Drug_Tot_Benes`, `Drug_Tot_Srvcs`, `Drug_Mdcr_Pymt_Amt`, `Med_Sprsn_Ind`, `Med_Tot_Benes`, `Med_Mdcr_Pymt_Amt`, `Bene_Avg_Age`, `Bene_Avg_Risk_Scre`, `Bene_Dual_Cnt`) and **11 columns** from *by Provider & Service* (`Rndrng_NPI`, `HCPCS_Cd`, `HCPCS_Drug_Ind`, `Place_Of_Srvc`, `Tot_Benes`, `Tot_Srvcs`, `Tot_Bene_Day_Srvcs`, `Avg_Sbmtd_Chrg`, `Avg_Mdcr_Alowd_Amt`, `Avg_Mdcr_Pymt_Amt`, `Avg_Mdcr_Stdzd_Amt`).

## §LEIE/NPPES (R2)
Full: [data_leie_nppes.md](data_leie_nppes.md)

- **LEIE fields & NPI share:** 18 columns (`LASTNAME..WVRSTATE`; use `www.oig.hhs.gov`, `dtype=str`, parse `'0'` dates as `NaT`, pin snapshot hash — Nov 2026 refresh has `84,224` rows through `2026-11-19`, plus `44` monthly supplements `2501`–`2610`). **10.71% (`9,023 / 84,224`; `8,844` unique, 100% Luhn-valid)** have an NPI (`0.18%` pre-2008; **`27.31%` in 2021–2026**).
- **Why 73% of 2021–2026 rows lack an NPI:** Among 2021–2026 primary-fraud physicians (`PHYSICIAN (MD, DO)`), **99.0% (`512 / 517`) already have an NPI in LEIE**. Virtually all `5,565` no-NPI primary-fraud rows are non-rendering aides, private employees, executives, or marketers who never hold a Part B rendering NPI.
- **Proposed matching approach (`D3`):**
  1. **Tier 1 (`match_method="npi"`, headline metrics per E4 C2):** Exact 10-digit Luhn-valid `NPI` join + `2025–26` reinstatement supplements, deduplicated to earliest in-window `EXCLDATE`.
  2. **Tier 2 (`match_method="name_addr_strict"`, sensitivity):** Pre-filter no-NPI rows (`2021+`) to Medicare-rendering roles; require exact normalized `Last + First` (or suffix-stripped `BUSNAME` / NPPES `Other Name`), compatible `MI`, exact `State`, **and** (`ZIP5` or `City` match across CMS / NPPES `npidata` + `pl_pfile`) with **unique candidate NPI (`count == 1`)** and compatible specialty. On a 150-NPI holdout benchmark this achieved **96.0%–100.0% precision** (meets a **≥95% `D4` gate**), whereas loose `Name + State` produced **14/14 false-positive collisions** on common clinician names (e.g. one common name in Houston, TX collided with 6 unrelated clinicians). Expect Tier 2 to add **~0–5 Part B positives** (PU learning stays gated out).
- **NPPES (`1.08 GB` zip / `11.0 GB` CSV, 330 cols) & Peer groups:** Never use NPPES `Deactivation Date`, `Last Update Date`, or current taxonomy/address as features (`E4 A5`). Use CMS Part B's built-in **`Rndrng_Prvdr_Type` (specialty only, 0% missing, ~105 groups)** with **`MIN_PEER_GROUP = 30`** + entity-type fallback, and use `Tot_Mdcr_Stdzd_Amt` for geographic cost adjustment instead of `specialty × state`.

## §3rd-party (R3)
Full: [data_third_party.md](data_third_party.md)

| Source | Provenance & Licence | Leakage / Quality Finding | Verdict |
|---|---|---|---|
| **OpenMedicare** (`openmedicare.us`) | CMS Part B `2014–2023` + LEIE (`TheDataProject.ai`); **CC BY 4.0** | Pools `2014–2023` with no year split (leaks 2023 into 2022; lacks CY2024); ML v2 scores (`auc=0.83`) trained on `2,198` LEIE positives over unsplit data | **Reference only** *(Do **not** use files/features; re-compute domain ratios like markup, HHI, E&M upcoding cleanly per `NPI × year` in `M3`)* |
| **Kaggle** (`nudratabbas`) | `10,000` rows × `20` cols; **CC0 Public Domain** | **100% synthetic** (`P0001..P0300`, no NPI, exact 50/50 gender, uniform 1/10 ICD-10 & `Uniform(0,29)` claim lag, `8.3%` synthetic fraud rate) | **Drop** |
| **GitHub ref** (`venomez-viper`) | CMS Part B `2019–2023` + LEIE; **`license: null`** (unlicensed) | Pre-split peer z-scores, random split, test-set weight tuning (see R6) | **Reference only** *(Zero code/data reuse)* |

## Decisions ready to lock in M1 (`PLAN §7`)
- **Data years:** Train = `CY2022` (`2023–2024` labels); Test = `CY2024` (`2025-01-01` → pinned snapshot cutoff, e.g. `2026-10-20` or `2026-11-19`, plus `2501–2610` reinstatements). Bulk CSVs only.
- **No-NPI matching & precision gate:** Tier 1 exact `NPI` for primary metrics; Tier 2 strict `Name + MI + State + (City|ZIP5) + unique NPI + role check` as sensitivity; **`D4` precision gate ≥ 95%** (hand-check 100% of Tier 2 + 50 Tier 1 matches).
- **Peer group:** CMS `Rndrng_Prvdr_Type` (**specialty only**, `MIN_PEER_GROUP = 30`, national `Ent_Cd` fallback for unseen/small specialties; geographic cost handled via `Stdzd_Amt`).
- **Use OpenMedicare features:** **No** (re-implement clean per-year domain ratios from raw CMS CSVs in `M3` if desired).
