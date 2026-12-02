# R5: Label timing and train/test split

**DRAFT — confirm against Jakub's R1.** R5, 26 Nov 2026. Sources: small API calls plus `data/leie_snapshot.csv` (84,093 rows, latest EXCLDATE 2026-10-20). The scripts are in `research/scripts/r5/`. Run them in this order: `count`, `match`, `splits`, `rein`, `old`, `recount`. Run them from the repo root. They read intermediate files from `$R5_DIR` (default `data/interim/r5/`, git-ignored): `presence.csv` is written by `match.py`, and the reinstatement CSVs downloaded from the OIG supplements page go in `$R5_DIR/dl/`.

## Findings
1. **CMS Part B by-Provider data exists for CY2013 to CY2024. There is no CY2025 file yet.**
   - Sources: the [catalogue](https://data.cms.gov/data.json) and the [API](https://data.cms.gov/data-api/v1/dataset/8889d81e-2ee7-448f-8713-f071038289b5/data/stats).
   - NPIs per year: 1,198,754 (2021), 1,230,293 (2022), 1,259,343 (2023) and 1,296,739 (2024).
   - 2024 has two distributions with the same row count. Use `8889d81e`.
   - The release lag is about 17–21 months: 2023 was "modified" on 2025-09-09 and 2024 on 2026-05-21. The first-release dates are unverified.
2. **LEIE monthly supplements only go back to Jan 2025.**
   - The [download page](https://oig.hhs.gov/exclusions/leie-database-supplement-downloads/) lists 2501 to 2610, although its text says "previous 12 months".
   - Every 2024-or-older URL I tested returned 404.
   - Wayback has dated copies of `UPDATED.csv` (2020-12, 2023-01, 2025-01; [API](https://archive.org/wayback/available?url=oig.hhs.gov/exclusions/downloadables/UPDATED.csv&timestamp=20230101)). Their contents are unverified, but they are the only fix for survivorship bias in pre-2025 label windows.
3. **Survivorship bias is small for recent windows.**
   - Every snapshot row has REINDATE=0, so reinstated providers have been removed.
   - The Jan 2025 to Oct 2026 supplements contain 1,199 reinstatements. Only 90 of these have an NPI and an exclusion date in 2021 or later.
   - Adding those back gives at most about 5 extra positives per split. Some may double-count, because 8 of them are also in the snapshot.
4. **Exclusions per year (all rows / rows with a usable NPI):**

   | Year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Oct) |
   |---|---|---|---|---|---|---|---|---|---|
   | All rows | 2,387 | 2,189 | 2,040 | 1,498 | 2,484 | 2,244 | 3,120 | 2,529 | 2,212 |
   | Usable NPI | 430 | 419 | 473 | 345 | 608 | 628 | 873 | 699 | 637 |

   Before 2008 there are fewer than 12 NPI rows a year.
5. **Only 867 of 3,763 NPIs excluded in 2021 or later (23%) billed Part B in any year from 2020 to 2024.** I checked this with an API `IN` filter on NPI for each year.
6. **Excluded providers stop billing, usually before the exclusion date.**
   - Of 5,031 NPIs excluded before 2021, only 2 appear in CY2022 data and 1 in CY2024. These may be waivers or NPI errors.
   - In the exclusion year itself, 7, 8 and 14 providers still billed in 2022, 2023 and 2024.
   - The last Part B billing year is mostly 1–3 years before the exclusion (435 of 555). That makes a **long label window** worth more than a gap.

## Recommended split
| Split | Features | Label window (EXCLDATE) | **Primary (R4)** | Sensitivity | All types | Primary base rate | Random hits @K=1000 (primary) |
|---|---|---|---|---|---|---|---|
| Train | CY2022 | 2023-01-01 to 2024-12-31 | **83** (+1 reinstated) | 107 (+1) | 167 (+4) | 0.0067% | ~0.07 |
| Test (out-of-time) | CY2024 | 2025-01-01 to snapshot date (2026-10-20) | **51** (+1 reinstated) | 59 (+2) | 153 (+5) | 0.0039% | ~0.04 |

- **Primary (R4)** = EXCLTYPE in {1128a1, 1128a3, 1128b1, 1128b7, 1128aa}, after normalising (strip, collapse whitespace, lowercase).
- **Sensitivity** = primary plus {1128b2, b3, b5, b6, b8, b15, b16, a4, brch sa, brch cia}.
- **All types** includes 1128b4 licence revocations (the largest group) and 1128a2.
- The (+n) figures are reinstated providers from the 2025–26 supplements who are not already in the snapshot.
- All counts are deduplicated by NPI and use NPI matches only.

**Why these years:**
- Both feature years avoid 2020 (COVID).
- The test window is exactly the period the supplements cover, so reinstatements can be added back.
- CY2024 is the newest data available.

**Sensitivities** (all types unless stated):
- A 6-month gap gives 150 train / 134 test positives.
- Counting only labels after the CMS release (2026-05-21) gives 64 test positives. This is the deployment-realistic caveat.
- Alternatives: t=2021 with 2022–23 labels gives 145; t=2023 with 2024–25 labels gives 149.

**No-leakage rules (for the E4 gate):**
1. Features come only from CY t, and labels start on 1 Jan of t+1. No gap is needed.
2. Drop from each cohort any NPI with an EXCLDATE before the label-window start. This removes the people who billed in their exclusion year and the train positives from the test set.
3. The model's inputs stop at 2024-12-31, and test labels start on 2025-01-01.
4. Future positives are train negatives. That is correct as of the cutoff, but it is PU label noise.
5. No LEIE-derived fields go into the features.

**Recommendation:** lock in train CY2022 → 2023–24 and test CY2024 → 2025-01 to 2026-10.
- With only 51 primary test positives (153 across all types) among 1.3M NPIs, **most peer groups will have 0 positives.**
  - Recall at small K has up to ±7 percentage points (1 SE) of sampling noise at n=51. If the team needs tighter numbers, report the all-types label set as a secondary result. The pilot found 0 of 12,616 dermatologists.
- Report Recall@K and Lift@K nationally, with K ≥ 1%.
- Compare peer groups only where there are at least 10 positives.
- Ask Jakub how much D3 name+state matching adds for the 89% of LEIE rows without an NPI. That is unverified, and many of those rows are entities or aides who don't bill Part B.
