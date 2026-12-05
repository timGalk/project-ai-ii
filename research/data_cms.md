# R1: CMS Medicare Part B — Years, Schemas, Sizes, Suppression & Access

Status: **complete, 5 Dec 2026** (Owner: Jakub). Verified directly against `https://data.cms.gov/data.json`, the CMS Data API v1 (`/stats` and `/data`), HTTP byte-range probes on every bulk CSV distribution, and 5,000-row samples across CY2013, CY2020, CY2022, CY2023, and CY2024. Reproduction scripts: [fetch_validation_data.py](scripts/r1_r3/fetch_validation_data.py) and [validate_r1_cms.py](scripts/r1_r3/validate_r1_cms.py).

---

## 1. Years available, row counts, and exact file sizes

Both Part B public use files (**by Provider** and **by Provider and Service**) cover **CY2013 through CY2024** (12 calendar years). **No CY2025 file exists yet** (typical CMS release lag is ~17 months after year-end; CY2024 was modified on `2026-05-21`). Licence: US Government public work (open public domain, no restrictions).

### 1.1 Medicare Physician & Other Practitioners — *by Provider* (1 row per `Rndrng_NPI` × year)

| Year | Canonical API UUID | Modified | Exact rows | Columns | Raw CSV size | CSV filename |
|---:|---|---|---:|---:|---:|---|
| 2013 | `483a68df-26a9-42a5-a24c-7458e5374f61` | 2025-03-26 | 956,251 | 56 | 310.8 MB | `MUP_PHY_R25_P05_V20_D13_Prov.csv` |
| 2014 | `100d9e00-03cd-4105-9f58-27f9bf9ab773` | 2025-03-26 | 986,657 | 56 | 320.6 MB | `MUP_PHY_R25_P05_V20_D14_Prov.csv` |
| 2015 | `fb870c06-27f2-4e15-b556-1731d794bb5b` | 2025-03-26 | 1,019,377 | 56 | 331.4 MB | `MUP_PHY_R25_P05_V20_D15_Prov.csv` |
| 2016 | `2691839a-99fb-45a1-9bd9-86905ba975cc` | 2025-03-26 | 1,053,958 | 56 | 345.6 MB | `MUP_PHY_R25_P05_V20_D16_Prov.csv` |
| 2017 | `44ea2789-993f-4d55-ac44-ed7f160b58fa` | 2025-03-26 | 1,088,687 | 81 | 413.5 MB | `MUP_PHY_R25_P07_V20_D17_Prov.csv` |
| 2018 | `900850df-c9a9-47ce-a9e0-d0ceae5a811f` | 2025-03-26 | 1,121,462 | 81 | 425.4 MB | `MUP_PHY_R25_P07_V20_D18_Prov.csv` |
| 2019 | `6a53afe5-1cbc-4b33-9dc8-926ee532dc66` | 2025-03-26 | 1,155,870 | 81 | 438.1 MB | `MUP_PHY_R25_P07_V20_D19_Prov.csv` |
| 2020 | `29d799aa-c660-44fe-a51a-72c4b3e661ac` | 2025-03-26 | 1,161,542 | 81 | 436.8 MB | `MUP_PHY_R25_P07_V20_D20_Prov.csv` |
| 2021 | `44e0a489-666c-4ea4-a1a2-360b6cdc19db` | 2025-03-26 | 1,198,754 | 81 | 451.5 MB | `MUP_PHY_R25_P07_V20_D21_Prov.csv` |
| **2022** | **`21555c17-ec1b-4e74-b2c6-925c6cbb3147`** | **2025-03-26** | **1,230,293** | **81** | **462.2 MB** | **`MUP_PHY_R25_P07_V20_D22_Prov.csv`** |
| 2023 | `8ba584c6-a43a-4b0b-a35a-eb9a59e3a571` | 2025-09-09 | 1,259,343 | 81 | 472.4 MB | `MUP_PHY_R25_P05_V20_D23_Prov.csv` |
| **2024** | **`8889d81e-2ee7-448f-8713-f071038289b5`** | **2026-05-21** | **1,296,739** | **81** | **485.2 MB** | **`MUP_PHY_R26_P05_V10_D24_Prov.csv`** |

*Note on 2024 duplicate API UUIDs:* In `data.json`, CY2024 lists both the dataset-level UUID (`8889d81e-2ee7-448f-8713-f071038289b5`) and a version-level alias (`4d0b2df0-1e99-4db7-a574-a571d99217f1`) with identical row counts (`1,296,739`) and columns (`81`), plus one single CSV download URL. Pin `8889d81e` (matching R5) and the direct CSV URL in `D1`.

### 1.2 Medicare Physician & Other Practitioners — *by Provider and Service* (1 row per `Rndrng_NPI` × `HCPCS_Cd` × `Place_Of_Srvc` × year)

| Year | Canonical API UUID | Modified | Exact rows | Columns | Raw CSV size | CSV filename |
|---:|---|---|---:|---:|---:|---|
| 2013 | `ad5e7548-98ab-4325-af4b-b2a7099b9351` | 2025-03-26 | 9,286,633 | 28 | 2,775.1 MB | `MUP_PHY_R25_P04_V20_D13_Prov_Svc.csv` |
| 2014 | `f63b48ae-946e-48f7-9f56-327a68da4e0b` | 2025-03-26 | 9,316,209 | 28 | 2,771.0 MB | `MUP_PHY_R25_P04_V20_D14_Prov_Svc.csv` |
| 2015 | `f8cdb11a-d5f7-4fbe-aac4-05abc8ee2c83` | 2025-03-26 | 9,496,848 | 28 | 2,837.5 MB | `MUP_PHY_R25_P04_V20_D15_Prov_Svc.csv` |
| 2016 | `7918e22a-fbfb-4a07-9f59-f8aab2b757d4` | 2025-03-26 | 9,714,896 | 28 | 2,910.1 MB | `MUP_PHY_R25_P04_V20_D16_Prov_Svc.csv` |
| 2017 | `85bf3c9c-2244-490d-ad7d-c34e4c28f8ea` | 2025-03-26 | 9,847,443 | 28 | 2,943.6 MB | `MUP_PHY_R25_P04_V20_D17_Prov_Svc.csv` |
| 2018 | `fb6d9fe8-38c1-4d24-83d4-0b7b291000b2` | 2025-03-26 | 9,961,865 | 28 | 2,980.5 MB | `MUP_PHY_R25_P04_V20_D18_Prov_Svc.csv` |
| 2019 | `867b8ac7-ccb7-4cc9-873d-b24340d89e32` | 2025-03-26 | 10,140,228 | 28 | 3,029.0 MB | `MUP_PHY_R25_P04_V20_D19_Prov_Svc.csv` |
| 2020 | `c957b49e-1323-49e7-8678-c09da387551d` | 2025-03-26 | 9,449,361 | 28 | 2,855.4 MB | `MUP_PHY_R25_P05_V20_D20_Prov_Svc.csv` |
| 2021 | `31dc2c47-f297-4948-bfb4-075e1bec3a02` | 2025-03-26 | 9,886,177 | 28 | 2,956.6 MB | `MUP_PHY_R25_P05_V20_D21_Prov_Svc.csv` |
| **2022** | **`e650987d-01b7-4f09-b75e-b0b075afbf98`** | **2025-03-26** | **9,755,427** | **28** | **2,924.7 MB** | **`MUP_PHY_R25_P05_V20_D22_Prov_Svc.csv`** |
| 2023 | `0e9f2f2b-7bf9-451a-912c-e02e654dd725` | 2025-10-28 | 9,660,647 | 28 | 2,920.5 MB | `MUP_PHY_R25_P05_V20_D23_Prov_Svc.csv` |
| **2024** | **`92396110-2aed-4d63-a6a2-5d6207d46a29`** | **2026-05-21** | **9,781,673** | **28** | **3,099.7 MB** | **`PHY_R26_P05_V10_D24_Prov_Svc.csv`** |

*Storage footprint for our recommended 2-year split (CY2022 + CY2024):*
- Raw CSVs: **0.95 GB** (*by Provider* CY2022 + CY2024) + **6.02 GB** (*by Provider & Service* CY2022 + CY2024) = **~7.0 GB total raw** (stream-convertible to Parquet in chunks during `D1`/`D2`).
- Parquet footprint (measured from 5,000-row sample compression): **~120–250 MB/year** for *by Provider* and **~300–615 MB/year** for *by Provider & Service* (even smaller once aggregated to 1 row per `NPI × year` HCPCS features).

---

## 2. Schema changes and real-world cross-year gotchas

1. **CMS harmonized historical column names (`Rndrng_*`):** CMS re-exported CY2013–CY2023 (`R25` release, March/Sept 2025) under the unified `Rndrng_NPI` / `Rndrng_Prvdr_*` naming convention. Older pre-2021 tutorials online cite legacy headers (`npi`, `nppes_provider_last_org_name`, `provider_type`, `line_srvc_cnt`); **none of those exist in the current CMS files**.
2. **Only one column-count change across all 12 years:**
   - *by Provider*: **56 columns in CY2013–CY2016** → **81 columns in CY2017–CY2024** (identical 81 columns across CY2017–CY2024). The 25 columns added in CY2017 are the Chronic Condition Warehouse (CCW) behavioral and physical health prevalence percentages (`Bene_CC_BH_*_Pct`, 11 cols; `Bene_CC_PH_*_Pct`, 14 cols).
   - *by Provider and Service*: **exact same 28 columns in every year CY2013–CY2024** (0 schema diffs).
3. **Gotcha #1 — String casing shift in CY2024 (`ALL CAPS` → `Title Case`):**
   - Verified empirically: in earlier releases (e.g. CY2013), name and address strings (`Rndrng_Prvdr_Last_Org_Name`, `Rndrng_Prvdr_First_Name`, `Rndrng_Prvdr_City`, `Rndrng_Prvdr_St1`) are uppercase (`"ENKESHAFI"`, `"CUMBERLAND"`), whereas in CY2024 they are mixed/title case (`"Enkeshafi"`, `"Bethesda"`).
   - **Rule for `D2`:** Always strip and `.upper()` name, city, street, and state strings during cleaning so cross-year checks and LEIE matching (`E4 C2`) do not break.
4. **Gotcha #2 — New Medicare Part B specialties introduced on 1 Jan 2024:**
   - Under the Consolidated Appropriations Act of 2023, Medicare Part B began covering **Marriage and Family Therapists (`Marriage and Family Therapist`)** and **Mental Health / Licensed Professional Counselors (`Licensed Professional Counselor`)** starting in CY2024.
   - Verified in our 5,000-row samples: both appear in CY2024 (`10` LPCs and `2` MFTs per 5,000 rows ≈ ~3,100 providers nationally) and **0 times in CY2022**.
   - **Rule for `M3`/`M4`:** Any peer-group z-score fitted on CY2022 (`train`) must define an explicit fallback (national entity-type median/MAD or Behavioral Health umbrella) for specialties with `<30` train peers or 0 train peers in CY2022.

---

## 3. Empirical validation of the `<11` beneficiary suppression rule & data integrity

Across all 8 validated 5,000-row samples (40,000 rows total across CY2013–CY2024):
- **Primary key uniqueness & NPI Luhn check:**
  - *by Provider*: 5,000 / 5,000 unique `Rndrng_NPI` per sample; **100.0% pass the ISO Luhn check-digit test** (prefix `80840`) and start with `1` or `2`.
  - *by Provider and Service*: **0 duplicate `(Rndrng_NPI, HCPCS_Cd, Place_Of_Srvc)` rows**; **100.0% Luhn pass rate**.
- **Row-level `<11` suppression rule:**
  - *by Provider*: Providers serving **fewer than 11 total Part B FFS beneficiaries** in the calendar year are omitted from the file completely. Verified: `min(Tot_Benes) == 11` in every year (`0` rows `<11`), and `0%` nulls on core billing totals (`Tot_HCPCS_Cds`, `Tot_Benes`, `Tot_Srvcs`, `Tot_Sbmtd_Chrg`, `Tot_Mdcr_Alowd_Amt`, `Tot_Mdcr_Pymt_Amt`, `Tot_Mdcr_Stdzd_Amt`, `Bene_Avg_Age`, `Bene_Avg_Risk_Scre`).
  - *by Provider and Service*: Any `(Rndrng_NPI, HCPCS_Cd, Place_Of_Srvc)` cell with **`<11` beneficiaries** is omitted from the file (`min(Tot_Benes) == 11`, `0%` nulls on all 7 utilization/payment columns). **Implication for `M3`:** summing `Tot_Srvcs` or `Avg_Mdcr_Pymt_Amt * Tot_Srvcs` across a provider's rows in *by Provider & Service* **under-sums** `Tot_Srvcs` / `Tot_Mdcr_Pymt_Amt` in *by Provider* whenever the provider billed rare HCPCS codes to `1–10` beneficiaries! Measuring that "suppressed tail share" (`1 - sum_service_pymt / provider_tot_pymt`) is actually a useful structural signal (diversified rare-code billing vs single-code concentration), and headline totals must always come from *by Provider*.
- **Column-level sub-count & counter-suppression (`*` and `#`) in *by Provider*:**
  - Drug vs Medical split (`Drug_*` and `Med_*` columns): suppressed in **11.76%** of CY2024 rows (`588 / 5,000`). Specifically, when `1 <= Drug_Tot_Benes < 11`, `Drug_Sprsn_Ind = '*'` and all `Drug_*` columns are blank; simultaneously `Med_Sprsn_Ind = '#'` (counter-suppression) and all `Med_*` columns are also blank so `Drug_Tot_Benes` cannot be algebraically recovered from `Tot_Benes - Med_Tot_Benes`! When `Drug_Tot_Benes == 0`, neither is suppressed (`0` is written explicitly).
  - Beneficiary demographic & chronic-condition sub-counts: heavily suppressed whenever a sub-cell has `<11` beneficiaries — in CY2024: `Bene_Dual_Cnt` (**30.6% blank**), `Bene_Age_LT_65_Cnt` (**48.0% blank**), `Bene_Race_Black_Cnt` (**68.2% blank**), `Bene_Race_API_Cnt` (**81.2% blank**), `Bene_CC_*_Pct` (**3.7% to 69.3% blank**, plus top-coded at `75%`).
  - **Rule for `D2`/`M3`:** Do **not** drop rows with blank `Drug_*`, demographic, or `Bene_CC_*` fields, and do **not** impute suppressed `*`/`#` cells as `0` without preserving a boolean suppression indicator (`drug_suppressed = Drug_Sprsn_Ind.isin(['*', '#'])`). Rely primarily on the **0%-missing core columns** (`Tot_*`, `Bene_Avg_Age`, `Bene_Avg_Risk_Scre`) plus HCPCS-level ratios.
- **Payment ordering invariants (CY2024 sample):** `Tot_Sbmtd_Chrg >= Tot_Mdcr_Alowd_Amt >= Tot_Mdcr_Pymt_Amt >= 0` held on **5,000 / 5,000 rows** (0 violations, 0 negative payments).

---

## 4. Bulk CSV vs CMS Data API

| Criterion | Bulk CSV (`downloadURL` in `data.json`) | CMS Data API (`/data-api/v1/dataset/{uuid}/data`) |
|---|---|---|
| Throughput (1 year *by Provider*, 1.3M rows) | **1 HTTP stream (~485 MB, ~15–40 s)** | Max `size=5000` per page → **260 paginated calls** (~4–8 min, rate-limit prone) |
| Throughput (1 year *by Provider & Service*, 9.8M rows) | **1 HTTP stream (~3.1 GB, ~2–4 min; chunked read)** | **1,957 paginated calls** (~40+ min; high risk of mid-run HTTP 429/502) |
| Reproducibility & `D1` checksums | Static versioned file (`MUP_PHY_R26_...csv`) → **exact SHA-256 hash** | JSON strings, order depends on query params |
| Targeted lookups (pilot / debugging) | Requires local file | Ideal for `IN` filter on small NPI lists (used in R2/R5) |

**Recommendation:** Use **direct bulk CSV downloads** (resolved dynamically or pinned from `data.cms.gov/data.json` with SHA-256 verification) for `D1`, streaming *by Provider & Service* via `pyarrow.csv` / chunked `pandas` directly into column-pruned Parquet so peak RAM stays `<1 GB`. Keep the Data API only for lightweight unit/smoke tests.

---

## 5. Concrete recommendation for M1 (years & canonical column lists)

### 5.1 Years to use (confirms R5)
- **Train features:** **CY2022** (labels: exclusions in `2023-01-01` → `2024-12-31`).
- **Out-of-time test features:** **CY2024** (labels: exclusions in `2025-01-01` → `2026-10-20` / pinned snapshot date).
- **Why:** Avoids CY2020 COVID distortions, uses identical 81-col / 28-col schemas, aligns the test label window with OIG's Jan 2025–Oct 2026 reinstatement supplements, and keeps total raw download to **2 years (~7.0 GB CSV → ~0.9 GB Parquet, or ~0.35 GB if HCPCS features are aggregated on the fly during `D2`)**. Optional CY2023 can be fetched later only if Timur wants a validation year or year-over-year trajectory check (subject to E4 A3).

### 5.2 Named column list to retain in `D2`

**From *by Provider* (33 of 81 columns — drops 48 high-missingness race/age sub-counts, RUCA text, and noisy CCW percentages):**
- **Identity & matching (13 cols — required by `D3` & `E4 C2`):**
  `Rndrng_NPI`, `Rndrng_Prvdr_Last_Org_Name`, `Rndrng_Prvdr_First_Name`, `Rndrng_Prvdr_MI`, `Rndrng_Prvdr_Crdntls`, `Rndrng_Prvdr_Ent_Cd`, `Rndrng_Prvdr_St1`, `Rndrng_Prvdr_City`, `Rndrng_Prvdr_State_Abrvtn`, `Rndrng_Prvdr_State_FIPS`, `Rndrng_Prvdr_Zip5`, `Rndrng_Prvdr_Cntry`, `Rndrng_Prvdr_RUCA`
- **Peer group & participation (2 cols):**
  `Rndrng_Prvdr_Type`, `Rndrng_Prvdr_Mdcr_Prtcptg_Ind`
- **Core utilization, charges & payments (7 cols — 0% missing):**
  `Tot_HCPCS_Cds`, `Tot_Benes`, `Tot_Srvcs`, `Tot_Sbmtd_Chrg`, `Tot_Mdcr_Alowd_Amt`, `Tot_Mdcr_Pymt_Amt`, `Tot_Mdcr_Stdzd_Amt`
- **Drug vs Medical split + suppression flags (8 cols):**
  `Drug_Sprsn_Ind`, `Drug_Tot_HCPCS_Cds`, `Drug_Tot_Benes`, `Drug_Tot_Srvcs`, `Drug_Mdcr_Pymt_Amt`, `Med_Sprsn_Ind`, `Med_Tot_Benes`, `Med_Mdcr_Pymt_Amt`
- **Beneficiary case-mix controls (3 cols — `Bene_Avg_Age` & `Bene_Avg_Risk_Scre` are 0% missing):**
  `Bene_Avg_Age`, `Bene_Avg_Risk_Scre`, `Bene_Dual_Cnt`

**From *by Provider and Service* (11 of 28 columns — aggregated to `Rndrng_NPI × year` features in `D2`/`M3`):**
- `Rndrng_NPI`, `HCPCS_Cd`, `HCPCS_Drug_Ind`, `Place_Of_Srvc`, `Tot_Benes`, `Tot_Srvcs`, `Tot_Bene_Day_Srvcs`, `Avg_Sbmtd_Chrg`, `Avg_Mdcr_Alowd_Amt`, `Avg_Mdcr_Pymt_Amt`, `Avg_Mdcr_Stdzd_Amt` (drops redundant repeated provider name/address/HCPCS long text columns while streaming, cutting I/O by >60%).
