# Evaluation research (R4 · R5 · R6) — summary

Owner: Nazarii. 26 Nov 2026. Each section is a short summary; the full write-up with sources lives in the file linked under it.
Status: **proposals for M1**, not locked decisions. R5 is a DRAFT until Jakub's R1 is in.

## §Labels (R4)
Full: [evaluation_labels.md](evaluation_labels.md)

- LEIE has **22 exclusion codes**. Normalise them by stripping spaces, collapsing inner whitespace and lowercasing. Unknown codes raise an error.
- **Primary label set:** `1128a1, 1128a3, 1128b1, 1128b7, 1128aa`. These are program-related crimes, health-care fraud felonies and misdemeanours, fraud/kickbacks, and civil monetary penalties.
  - 33,829 LEIE rows, of which **4,367 have a usable NPI**.
- **Sensitivity set:** the primary set plus `b2, b3, b5, b6, b8, b15, b16, a4, brch sa, brch cia`.
  - 40,281 rows, 5,638 with a usable NPI.
- **Excluded:** `1128b4` (license revocation, 39.8% of LEIE), `a2` (patient abuse), `b14`, `b11`, `b12`, `1156` and `1160`. These are not billing behaviour.
- **Unverified meanings:** `1128aa`, `brch sa`, `brch cia` and `1160` are explained only by third-party sources.
- **Counts re-checked** by the main session against `data/leie_snapshot.csv`: they match exactly.

## §Split (R5) — DRAFT, confirm against Jakub's R1
Full: [evaluation_split.md](evaluation_split.md)

| Split | Features | Label window (exclusion date) | Positives: primary set | Sensitivity set | Base rate (primary) |
|---|---|---|---|---|---|
| Train | CY2022 | 2023-01-01 → 2024-12-31 | **83** | 107 | 0.0067% |
| Test (out of time) | CY2024 | 2025-01-01 → 2026-10-20 | **51** | 59 | 0.0039% |

Positives = providers with a usable NPI who bill Part B in the feature year and were not excluded before the window. The counts are recounted with the §Labels sets, and adding back reinstated providers adds about +1. If all exclusion types were counted, the numbers would be 167 / 153.

- **CMS Part B by-Provider years:** CY2013–CY2024 exist; there is no CY2025 file yet.
- **No leakage:**
  - Model inputs end on 2024-12-31 and test labels start on 2025-01-01.
  - Any NPI excluded before its label window starts is dropped.
  - Excluded providers really do stop billing: of 5,031 NPIs excluded before 2021, only 2 bill in 2022.
- **Survivorship:**
  - `REINDATE` is 0 on every snapshot row.
  - The OIG monthly supplements only reach back to Jan 2025, so reinstated providers can only be added back for the test window.
- ⚠️ **Only 51 test positives.** A random top-1000 list catches about 0.04 of them. With 51 positives, Recall@K moves by roughly ±0.14 (95% CI), and no peer group will reach 10 positives.

## §Methods (R6)
Full: [evaluation_methods.md](evaluation_methods.md)

- **Recommended MVP: a composite robust peer-group z-score.**
  - Median/MAD within each specialty, fitted on the train split only, with at least 30 peers per group.
  - Scores only the upper tail of per-unit features; volume stays out of the score.
- **Isolation Forest** is a sanity check only. In the pilot it overlapped 61 of 76 top-2% picks with peer z and was less stable (Jaccard 0.73–0.79 vs 0.97).
- **PU learning is out for the MVP.** The R6 gate needs at least about 300 matched positives, with at least about 100 in the test set. The test set has 51 (unless Jakub's name matching in D3 adds a lot). The reference repo gained less than one SD from PU even with 473 positives.
- **Pilot ablation:** the small-practice skew came from two-sided scoring. Scoring only the upper tail cuts the small-practice share of the top 2% from 0.75 to 0.28. A hard volume floor brings that share to 0, but makes the ranking correlate with payment (Spearman +0.45), which is the "expensive = risky" trap.
  - Use shrinkage instead of a floor.
  - Report small-practice share and Spearman correlation with payment for every ranking.
- **SHAP deliverable (plan §2):** the composite score is the mean of per-feature upper-tail z-scores (`mean(clip(z, 0))`; see `scripts/r6/abl.py`). Because that score is additive, each feature's term, centred on its training mean, is exactly its SHAP value. So the "top 3 reasons" can be read straight off the score. If the team changes the composite to something non-additive, such as a max, this no longer holds. Timur to confirm in M1.
- **From the reference repo:**
  - *Copy:* split by NPI with an overlap assertion, report mean ± SD over several seeds, and use the single-feature AUC leakage probe.
  - *Avoid:* peer statistics computed before the split, a random split with no out-of-time test, a single current LEIE snapshot, known-excluded providers labelled 0, and tuning on the test set.

## What this means for the metrics (E1/E5)
- Report **national** Recall@K and Lift@K. **K = 1% is the main figure**; at K = 100/500/1000, precision will mostly be 0.
- Peer-group metrics will likely be skipped, because no group reaches 10 positives. Report the peer-group *composition* of the top K instead, plus the list of skipped groups.
- With 51 positives, add bootstrap confidence intervals to every @K number (Recall@K is about ±0.14). Consider reporting all exclusion types as a secondary label set (153 test positives).

## Decisions needed in M1
1. Primary label set: keep `1128aa` in or not?
2. Split years (CY2022 train / CY2024 test): lock once R1 is in.
3. MVP = composite peer z, with Isolation Forest as a check. PU is out unless D3 lifts the positives to at least about 100 in test.
4. Report all exclusion types as a secondary label set? (Recommended: yes.)
5. Peer group: specialty only. Specialty × state leaves too many groups with no positives.
