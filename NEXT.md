# Next steps to 10 Dec

Status on 7 Dec: research R1–R6 is merged, E1 metrics + E3 baseline code are on `main`, and the M1 decisions are locked in [PLAN.md §7](PLAN.md). Nothing below needs new research. Each step names the file it produces, so the next person knows what to expect.

**Setup (everyone):** `pip install -r requirements.txt && pytest -q`. Run everything from the repo root.

**Critical path:** D1 → D2 → D3 → E2 → M4 → E5. If D3 isn't done by the end of 8 Dec, say so right away.

---

## Jakub: data (D1 → D4, then D5)

| Task | Output | Contents | Done when |
|---|---|---|---|
| **D1** download | `src/data/download.py` → `data/raw/` | Part B *by Provider* CSVs for CY2022 + CY2024 (~0.95 GB, bulk CSV, not the API). LEIE `UPDATED.csv` (or Nazarii's 2026-10-20 copy). Reinstatement supplements `2501rein.csv`–`2610rein.csv` | `data/raw/manifest.json` has the url, sha256, size and fetch time for each file, plus LEIE `max(EXCLDATE)` |
| **D2** clean | `data/processed/partb.parquet` | One row per `(npi, year)`. The 33 *by Provider* columns from `research/data.md`. `npi` as string, text `.strip().upper()`, numerics as float, `drug_suppressed` flag (never impute `*`/`#` as 0) | `(npi, year)` unique, `Tot_Benes >= 11`, 0 nulls in `Tot_*` |
| **D3** match | `data/processed/labels_raw.parquet` | **All** LEIE exclusion events with a valid NPI (snapshot + reinstatements). Columns: `npi, excl_date, rein_date, excl_type` (normalised: strip, collapse spaces, lowercase), `match_method="npi"`, `source_file`. Don't dedupe here (E2 does it per window) | Match counts by exclusion year written down |
| **D4** gate | `reports/data_quality.md` | Hand-check 50 random NPI matches against CMS name/state. Coverage: % of providers and % of payments with all features | Match precision ≥ 95% |
| **D5** one command | `run.py` (or `Makefile`) | download → clean → match → labels → features → score → evaluate | Works from a clean clone |

**Not doing:** NPPES, *by Provider & Service*, name-based matching.

## Nazarii: evaluation (E1 → E5)

| Task | Output | Contents | Can start |
|---|---|---|---|
| **E1** update | `src/eval/metrics.py` + tests | Add `roc_auc` (rank-based, average ranks for ties), `positive_percentiles`, `recall_curve` (by share of providers and by share of payments), `paired_bootstrap(scores_a, scores_b, labels, n=10_000, seed=0)` (resample positives and unlabelled separately), and `wilcoxon_paired` on the positives' percentile ranks. Set `DEFAULT_KS = (0.01, 0.05)` and report 100/500/1000 as hit counts only | **Now** |
| **E2** labels | `src/eval/labels.py` + `eval_config.json` | `build_split(partb, labels_raw, feature_year, label_start, label_end, codes) -> npi, feature_year, y`. Drop NPIs excluded before `label_start`, cap at 2026-10-20, use the primary codes from PLAN §7, and also build the sensitivity set. Freeze years, codes, cutoff and K in `eval_config.json` | After D3 |
| **E3** baselines | `reports/baselines.md` | Random (5 seeds), total payment, peer z-score, scored on the test split with E1 | After E2 |
| **E4** gate | `reports/leakage.md` | Run `reports/leakage_checklist.md`. **No test numbers are shared until it passes** | After E2 |
| **E5** final eval | `reports/evaluation.md` | Model vs. 3 baselines: AUC + Recall@1% with 95% CIs, paired differences, secondary metrics, the same on the sensitivity label set, the small-practice share of the top 1% and Spearman correlation with payment (R6) | After M4 |

## Timur: model + write-up (M3 → M6)

| Task | Output | Contents |
|---|---|---|
| **M3** features | `src/features/build.py` | Per `(npi, year)`, per-unit only (no volume): `srvcs_per_bene`, `stdzd_pymt_per_bene`, `stdzd_pymt_per_srvc`, `markup = Tot_Sbmtd_Chrg / Tot_Mdcr_Alowd_Amt`, `drug_pymt_share`, `risk_adj_pymt_per_bene = stdzd_pymt_per_bene / Bene_Avg_Risk_Scre` |
| **M4** model | `src/model/peer_z.py` → `data/processed/scores_2024.parquet` | `fit(train)` computes median/MAD per `Rndrng_Prvdr_Type` on CY2022 (n ≥ 30, else `Ent_Cd` national fallback). `score(test)` = `mean(clip(z, 0))`. Save `npi, score` + each feature's contribution. Isolation Forest as a sanity check |
| **M5** reasons | columns in the ranked list | The score is additive, so each feature's contribution is its SHAP value. Top 3 reasons = the 3 features with the largest `clip(z, 0)` |
| **M6** write-up | `REPORT.md` | Problem, approach, results, limitations. Wording: "retrieves OIG-excluded providers", not "detects fraud" |

M3/M4 can be written and tested on a small synthetic DataFrame before D2 lands.

---

## Rules for the last 3 days
- Every reported number comes from `src/eval/`, not a notebook.
- No tuning on the test split. If the model doesn't beat "rank by total payment", report that honestly, with CIs.
- Push small PRs often. Timur reviews and merges.
