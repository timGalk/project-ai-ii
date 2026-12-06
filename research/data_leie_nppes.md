# R2: OIG LEIE + NPPES — Schemas, NPI Coverage, Entity Matching & Peer Groups

Status: **complete, 5 Dec 2026** (Owner: Jakub). Verified against the live OIG LEIE snapshot (`UPDATED.csv`, 84,224 rows, latest `EXCLDATE` `2026-11-19`), all 44 OIG monthly supplement CSVs (`2501`–`2610`), the NPPES V.2 Monthly Full Replacement & Deactivation ZIP archives (`November 2026`), the CMS Medicare Provider & Supplier Taxonomy Crosswalk (`555` rows), and a live 478-record matching benchmark against the NPPES v2.1 API and CMS Part B CY2022/CY2024. Scripts: [fetch_validation_data.py](scripts/r1_r3/fetch_validation_data.py) and [validate_r2_leie_nppes.py](scripts/r1_r3/validate_r2_leie_nppes.py).

---

## 1. OIG LEIE schema, snapshot rotation, and parsing gotchas

- **Canonical download URLs:** Use `https://www.oig.hhs.gov/exclusions/downloadables/UPDATED.csv` (~10.8 MB) and `https://www.oig.hhs.gov/exclusions/leie-database-supplement-downloads/` (**gotcha for `D1`:** bare `oig.hhs.gov` intermittently fails DNS resolution in some environments while `www.oig.hhs.gov` resolves reliably — try `www.` first with fallback).
- **Monthly rotation warning (`D1` / `E4 C1`):** Between 26 Nov 2026 (`84,093` rows, max `EXCLDATE = 2026-10-20`) and 5 Dec 2026 (`84,224` rows, max `EXCLDATE = 2026-11-19`), OIG rotated `UPDATED.csv` to the November 2026 release (+131 net rows, +99 valid NPIs). **`D1` must record the SHA-256 hash and `max(EXCLDATE)` in a manifest**, and `E2` must cap `test.label_end` at the agreed cutoff date (`eval_config.json`).
- **Monthly supplements (`2501excl.csv`..`2610excl.csv` and `2501rein.csv`..`2610rein.csv`):** 22 exclusion + 22 reinstatement CSVs exist on the OIG page (Jan 2025 – Oct 2026), containing `1,199` reinstatement rows (`267` with valid NPI). Pre-2025 supplement URLs return HTTP 404.
- **18 columns (exact header order):**
  `LASTNAME`, `FIRSTNAME`, `MIDNAME`, `BUSNAME`, `GENERAL`, `SPECIALTY`, `UPIN`, `NPI`, `DOB`, `ADDRESS`, `CITY`, `STATE`, `ZIP`, `EXCLTYPE`, `EXCLDATE`, `REINDATE`, `WAIVERDATE`, `WVRSTATE`
- **Validated integrity & parsing gotchas:**
  1. `NPI` is `'0000000000'` (or `'0'` if parsed as int) on **75,201 of 84,224 rows (89.29%)**. Always read LEIE with `dtype=str, keep_default_na=False`.
  2. All **9,023 non-zero 10-digit NPIs (100.0%) pass the ISO Luhn check-digit check** (`80840` prefix; `0` malformed NPIs). However, **179 rows are duplicate NPIs** (`8,844` unique NPIs across `9,023` rows) because providers can be excluded more than once — deduplicate per label window keeping the earliest qualifying `EXCLDATE` (`E4 C2`).
  3. `EXCLDATE`, `REINDATE`, and `WAIVERDATE` are `YYYYMMDD` integers where `'0'` means missing (`0` unparseable `EXCLDATE` rows; range `1977-07-01` to `2026-11-19`; `REINDATE != '0'` on **0** snapshot rows; `WAIVERDATE != '0'` on **2** rows).
  4. Individual vs Entity split: `80,678` individuals (`LASTNAME` non-empty; **98.93%** have `DOB`) vs `3,546` entities (`BUSNAME` non-empty, `LASTNAME` blank; `676` have NPI = `19.06%`). Note: SSN/EIN is **not** in the public CSV (Privacy Act) and `DOB` is **not** in public NPPES or CMS Part B, so `DOB` cannot be used for automated joins.

---

## 2. Exact % of LEIE records with an NPI — and why 89.3% lack one

Overall, **10.71% (`9,023 / 84,224`)** of LEIE rows carry a valid NPI (`8,844` unique NPIs). Decomposing by exclusion era and provider category explains almost all of the missing 89.29%:

| Exclusion Era (`EXCLDATE`) | Total LEIE rows | Valid NPI rows | **% with NPI** | R4 Primary Fraud rows | Primary Fraud w/ NPI | **Primary Fraud % NPI** |
|---|---:|---:|---:|---:|---:|---:|
| `1977–2007` (pre-NPI era; NPI launched May 2007) | 35,413 | 62 | **0.18%** | 10,535 | 23 | **0.22%** |
| `2008–2020` | 34,533 | 5,062 | **14.66%** | 15,738 | 2,330 | **14.80%** |
| **`2021–2026` (our train/test label era)** | **14,278** | **3,899** | **27.31%** | **7,602** | **2,037** | **26.80%** |
| **All years (`1977–2026`)** | **84,224** | **9,023** | **10.71%** | **33,875** | **4,390** | **12.96%** |

**Crucial finding — who are the 73.2% without an NPI in `2021–2026` primary fraud (`5,565` rows)?**
Cross-tabulating `GENERAL` × `has_npi` on all `7,602` primary-fraud rows (`1128a1, 1128a3, 1128b1, 1128b7, 1128aa`) in `2021–2026`:
- **`PHYSICIAN (MD, DO)`:** **512 WITH NPI vs ONLY 5 WITHOUT NPI → 99.03% NPI coverage!**
- **`DME COMPANY`:** **40 WITH NPI vs 2 WITHOUT NPI → 95.2% NPI coverage!**
- **`PHYSICIAN PRACTICE`:** **13 WITH NPI vs 5 WITHOUT NPI → 72.2% NPI coverage!**
- Virtually all `5,565` no-NPI rows are **non-rendering personnel who never hold a Medicare Part B rendering NPI**:
  - `EMPLOYEE - PRIVATE S`: `1,689` (billing clerks, office managers, drivers, aides)
  - `BUS OWNER/EXEC`: `1,453` (non-clinician corporate executives/owners)
  - `INDIVIDUAL (UNAFFILIATED)`: `1,250` (patient recruiters/cappers, marketers, beneficiaries)
  - `IND- LIC HC SERV PRO`: `997` (dominated by `NURSE/NURSES AIDE` and `PERSONAL CARE PROVIDER` who do not bill Part B directly)

This directly answers R5's open question: **exact NPI matching already captures ~99% of excluded physicians in 2021–2026**, and name+address matching of no-NPI rows can add **at most a handful (~0–5) of genuine Part B positives**, **not** hundreds (so R6's PU-learning gate of ≥100 test positives will not be crossed by D3).

---

## 3. NPPES dissemination schema, sizes, and temporal leakage (`E4 A5`)

Inspected directly from `https://download.cms.gov/nppes/NPPES_Data_Dissemination_November_2026_V2.zip` (**1,078.1 MB compressed**):

| File inside Monthly V.2 ZIP | Uncompressed size | Columns | Key fields for our project |
|---|---:|---:|---|
| `npidata_pfile_20050523-20261102.csv` | **11,230.8 MB (11.0 GB)** | **330** | `NPI`, `Entity Type Code` (`1`=Ind, `2`=Org), `Provider Organization Name (Legal Business Name)`, `Provider Last Name (Legal Name)`, `Provider First Name`, `Provider Middle Name`, `Provider Credential Text`, `Provider Other Organization/Last/First Name`, Mailing & Primary Practice `City`/`State`/`Postal Code`, `Provider Enumeration Date`, `Last Update Date`, `NPI Deactivation Reason Code`, `NPI Deactivation Date`, `NPI Reactivation Date`, `Healthcare Provider Taxonomy Code_1..15`, `Healthcare Provider Primary Taxonomy Switch_1..15`, `Authorized Official Last/First Name` |
| `pl_pfile_20050523-20261102.csv` | 117.2 MB | 10 | Secondary practice location `Address Line 1`, `City Name`, `State Name`, `Postal Code` per `NPI` |
| `othername_pfile_20050523-20261102.csv` | 48.1 MB | 4 | Alternate DBA / former organization names for Type 2 NPIs (`NPI`, `Provider Other Organization Name`, `Type Code`) |
| `endpoint_pfile_20050523-20261102.csv` | 121.1 MB | 19 | Digital health endpoints (not needed) |
| `NPPES_Deactivated_NPI_Report_110926_V2.zip` | 2.6 MB (5.4 MB `.xlsx`) | 2 | Deactivated NPI list + deactivation date |

**Temporal leakage warning (`E4 A5`):** Historical point-in-time NPPES snapshots are not hosted by CMS, and in our ground-truth check **8 of 150 (5.3%)** recently excluded NPIs were already deactivated/missing from active NPPES API search, while **36 of 130 (27.7%)** active matches had a different state in NPPES than on their LEIE exclusion record (providers move or update addresses around investigations). **Rule:** Never use `NPI Deactivation Date`, `Last Update Date`, or current NPPES status/address/taxonomy as model features (`X_COLS`). Use NPPES **strictly for static identity verification and no-NPI candidate resolution in `D3`**.

---

## 4. Empirical matching benchmark & proposed `D3` matching pipeline

### 4.1 Ground-truth holdout benchmark (150 known-NPI excluded individuals, 2021–2026)
We hid the known NPI on 150 `2021–2026` LEIE individuals, queried NPPES (`last_name`, `first_name`, `state`), and scored five deterministic matching tiers:

| Tier | Deterministic rule (requiring **unique** candidate `count == 1`) | True Pos | False Pos | Ambiguous (`>1` dropped) | **Precision** | Recall (of 150) |
|---|---|---:|---:|---:|---:|---:|
| **T1** | Exact `Last + First + Middle Initial + State + ZIP5` | 13 | **0** | 0 | **100.0%** | 8.7% |
| **T2** | Exact `Last + First + Middle Initial + State + City` | 21 | **0** | 0 | **100.0%** | 14.0% |
| **T3** | Exact `Last + First + compatible MI + State + ZIP5` | 24 | 1 | 0 | **96.0%** | 16.0% |
| **T4** | Exact `Last + First + compatible MI + State + City` | 36 | 1 | 1 | **97.3%** | 24.0% |
| *T5 (unsafe)* | Unique `Last + First + compatible MI + State` (no city/ZIP check) | 86 | 1* | 8 | *98.9% on GT, **0% on no-NPI!*** | 57.3% |

*\*Why `T5` (`Name + State` without City/ZIP + Specialty check) is a catastrophic trap on real no-NPI rows:*
We also tested **200 randomly sampled `2021–2026` primary-fraud no-NPI individuals** and **all 68 primary-fraud no-NPI organizations** against NPPES and CMS Part B (CY2022 + CY2024):
- Under loose `Name + State`, **14 of 200 individuals collided with an active CMS Part B provider — and 14 of 14 (100%) were FALSE POSITIVES.** Typical collisions from the audit:
  - A common name in Houston, TX (excluded business owner/executive at a clinic) collided with **6 unrelated Texas clinicians** sharing that first and last name (an anesthesiologist, an NP, an optometrist and 3 family-practice physicians, all at different ZIPs).
  - An excluded home-health employee in Virginia prefix-collided via NPPES with an unrelated ophthalmologist in another Virginia city whose first name shares the same prefix.
  - An excluded employee in Florida prefix-collided via NPPES with two unrelated physicians elsewhere in Florida whose first names differ by one letter.
- Under our **strict City/ZIP5 + exact First/Last + compatible MI** filter (`T1–T4`), **0 of 200 no-NPI individuals** and **0 of 68 no-NPI organizations** matched any CMS Part B provider (`2 / 200` matched a non-Part-B NPPES nurse/aide record).

### 4.2 Proposed `D3` matching pipeline (locks `PLAN §7` item #3)

1. **`match_method = "npi"` (Tier 1 — Primary label set for headline metrics, per `E4 C2`):**
   - Exact join `LEIE.NPI == CMS.Rndrng_NPI` after filtering `LEIE.NPI` to 10-digit Luhn-valid strings (`!= '0000000000'`).
   - Also merge reinstatement rows from `2501rein.csv`–`2610rein.csv` (`REINDATE` preserved) for the CY2024 test window.
2. **`match_method = "name_addr_strict"` (Tier 2 — High-precision fallback, reported as sensitivity in `E2`/`E5`):**
   - **Pre-filter LEIE no-NPI rows** (`EXCLDATE >= '20210101'`) to Medicare-plausible rendering categories (drop `EMPLOYEE - *`, `INDIVIDUAL (UNAFFILIATED)`, `NURSE/NURSES AIDE`, `PERSONAL CARE PROVIDER`, `PHARMACY TECHNICIAN`, `RECIPT/BENEFICIARY`).
   - **Match directly against CMS Part B provider identity columns** (`Rndrng_Prvdr_Last_Org_Name`, `First_Name`, `MI`, `City`, `State_Abrvtn`, `Zip5`, `Ent_Cd`) **cross-checked against NPPES (`npidata` + `pl_pfile` + `othername_pfile`)**:
     - *Individuals (`Ent_Cd == 'I'`):* Exact normalized `LASTNAME == Last_Org_Name` AND exact `FIRSTNAME == First_Name` (no prefix/nickname expansion) AND compatible middle initial (`MIDNAME[:1] == MI[:1]` whenever both non-empty) AND exact `STATE` AND (`ZIP5` match OR exact `CITY` match across CMS / NPPES primary or secondary practice locations) AND **unique candidate NPI (`n_candidates == 1`)** AND compatible clinical credential/specialty.
     - *Organizations (`Ent_Cd == 'O'`):* Exact normalized `BUSNAME` (after stripping punctuation and legal suffixes `LLC, INC, CORP, PC, PA, PLLC, LTD`) matching CMS `Last_Org_Name` or NPPES Legal / Other Organization Name + exact `STATE` + (`ZIP5` or `CITY`) + **unique candidate NPI (`n_candidates == 1`)**.
   - **Minimum acceptable match-precision gate (`D4`):** **≥ 95%** on hand-audited matches (`D4` audits all Tier-2 matches — since Tier 2 will yield `<25` Part B rows nationally, **100% of Tier-2 matches can be hand-verified**, plus a random sample of 50 Tier-1 NPI matches!).

---

## 5. Taxonomy → Peer Group (`PLAN §7` item #4)

We validated the **CMS Medicare Provider and Supplier Taxonomy Crosswalk** (`555` rows: `457` NUCC Taxonomy Codes → `128` Medicare Specialty Codes / `152` descriptions) against CMS Part B CY2024:
- **Every single CMS Part B row already carries `Rndrng_Prvdr_Type` (0.0% missing)** — CMS's own curated Medicare specialty derived at claim adjudication time (87 distinct values in our 5,000-row sample; ~105 nationally). Stripping the `Physician/` / `Practitioner/` / `Supplier/` prefix in the Crosswalk matches **79 / 87 (90.8%)** verbatim, with the remainder being minor aliases (`Cardiology` vs `Cardiovascular Disease (Cardiology)`) plus 2024's newly covered `Licensed Professional Counselor` and `Marriage and Family Therapist`.
- **Why use CMS `Rndrng_Prvdr_Type` directly instead of NPPES `Taxonomy Code_1`:**
  1. **Zero missingness & zero NPPES join needed for features** (eliminates downloading/parsing an 11 GB CSV just for specialties and eliminates `E4 A5` post-hoc taxonomy-update leakage!).
  2. **Reflects actual Medicare Part B billing specialty** rather than self-reported 2008 enrollment taxonomy (e.g., an MD who enrolled under Internal Medicine in 2009 but practices Pain Management or Sleep Medicine).
  3. **Clean granularity (~105 groups vs 457+ noisy NUCC sub-taxonomies).**
- **`specialty` vs `specialty × state`:** Lock **`Rndrng_Prvdr_Type` (specialty only)** with **`MIN_PEER_GROUP = 30`** (pooling smaller or unseen specialties like 2024 LPCs/MFTs into an `Ent_Cd`-stratified national fallback). Splitting into `specialty × state` (~5,500 cells) leaves hundreds of cells below 30 providers and virtually every cell with 0 test positives (51 total test positives across 1.3M NPIs). Geographic cost differences are already handled cleanly by CMS's **`Tot_Mdcr_Stdzd_Amt` / `Avg_Mdcr_Stdzd_Amt`** (geographic-wage-adjusted standardized Medicare payment, 0% missing in Part B!).
