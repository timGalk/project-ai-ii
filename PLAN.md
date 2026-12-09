# Healthcare Fraud Risk Ranking — Project Plan

**Team:** Timur Halkin (lead / owner) · Jakub Gruszka · Nazarii Zavhorodnii
**Context:** AI2 lab · Lean Canvas v0.1 (22 Oct 2026)
**Deadline: 10 Dec 2026**

> Historical plan, locked 7 Dec. The final implementation adds supervised modeling and same-year peer normalization. See REPORT.md §4, README.md and NEXT.md for the integrated design and verification status.

---

## 1. Goal & scope

Rank Medicare providers by **fraud risk** using public CMS billing data. Confirmed fraud labels barely exist, so we **rank** providers instead of classifying them yes/no. We use the OIG exclusion list (LEIE) as **weak labels** for evaluation.

| In scope | Out of scope |
|---|---|
| CMS Part B *by Provider* (CY2022, CY2024), LEIE | Deployment, cloud, real-time scoring, dashboard |
| Batch risk ranking + SHAP reasons per provider | *by Provider & Service* (HCPCS-level), NPPES, name-based matching, Part D, DMEPOS, Outpatient (only if time is left) |
| Offline evaluation with LEIE @K metrics vs. baselines | Production metrics (mention in the write-up only) |

## 2. What we hand in on 10 Dec

1. A **reproducible pipeline**: download → clean → features → score → evaluate
2. A **ranked provider list** with the top SHAP reasons per provider
3. An **evaluation report**: AUC + Recall@K vs. baselines (with CIs), out-of-time results, peer-group breakdown, data-quality gates
4. A **short write-up**: problem, approach, results, limitations

---

## 3. Roles

| Person | Role | Owns |
|---|---|---|
| **Timur** | Lead / owner | Decisions, repo, features + model, SHAP, integration, write-up |
| **Jakub** | Data | Data research, downloads, cleaning, CMS ↔ LEIE ↔ NPPES matching, data-quality gates |
| **Nazarii** | Evaluation | Eval research, label definition, splits, metrics code, baselines, leakage checks, eval report |

---

## 4. Task board

Task IDs: `R` = research · `D` = data · `E` = evaluation · `M` = model / lead.
**Rule:** a task is done only when its *Done when* check passes. Move to the next task only after its *Needs* tasks are done.

### Phase 1: Research (keep it short: findings + a recommendation, 1 page max)

| ID | Owner | Task | Output | Done when | Needs |
|---|---|---|---|---|---|
| R1 | Jakub | CMS Part B: years available, columns, size, suppression rule (<11 benes), column changes across years, CSV vs API | `research/data.md` § CMS | The years to use and the column list are named | — |
| R2 | Jakub | LEIE + NPPES: field lists, **% of LEIE records with an NPI**, how to match the rest (name + address via NPPES), taxonomy → peer group | `research/data.md` § LEIE/NPPES | A matching approach is proposed | — |
| R3 | Jakub | Check third-party sources: OpenMedicare (provenance, licence, leakage risk), Kaggle (synthetic?) | `research/data.md` § 3rd-party | Each one is marked *use / reference only / drop* | — |
| R4 | Nazarii | Label definition: which LEIE exclusion types are fraud-relevant | `research/evaluation.md` § Labels | A list of types with a 1-line reason for each | — |
| R5 | Nazarii | Label timing + split: feature year(s), label window, out-of-time test year | `research/evaluation.md` § Split | Concrete years are proposed, with no leakage | R1 |
| R6 | Nazarii | Methods scan: PU learning, Isolation Forest, peer-group z-score. Also how the GitHub reference project evaluates | `research/evaluation.md` § Methods | One method is recommended for the MVP | — |
| M1 | Timur | Review R1–R6, lock decisions (§7) | Decisions ticked in §7 | All boxes in §7 are ticked | R1–R6 |
| M2 | Timur | Repo + env: layout, `requirements.txt`, `.gitignore` for `data/` | Repo skeleton | `pip install -r requirements.txt` works | — |

### Phase 2: Data & evaluation harness (in parallel)

| ID | Owner | Task | Output | Done when | Needs |
|---|---|---|---|---|---|
| D1 | Jakub | Download scripts for the chosen years of Part B, LEIE and NPPES | `src/data/download.py` | Re-running fetches the same files | M1, M2 |
| D2 | Jakub | Clean + unify Part B across years (one schema) | `data/processed/partb.parquet` | One row per NPI × year, with types checked | D1 |
| D3 | Jakub | CMS ↔ LEIE match (NPI first, then name + address) | `data/processed/labels_raw.parquet` | Match counts reported by method | D2 |
| D4 | Jakub | **Gate:** hand-check about 50 matches, plus coverage stats | `reports/data_quality.md` | Match precision and coverage numbers written down | D3 |
| E1 | Nazarii | Metrics: Recall@K, Precision@K, Lift@K + peer-group version | `src/eval/metrics.py` + tests | Tests pass on a toy example | M2 |
| E2 | Nazarii | Build labels from D3 using the R4/R5 rules + the train/test split | `src/eval/labels.py` | Base rate per split is reported | D3, M1 |
| E3 | Nazarii | Baselines: random, rank by total payment, peer-group z-score | `reports/baselines.md` | All 3 scored with E1 | E1, E2 |
| E4 | Nazarii | **Gate:** leakage checklist, run against the pipeline | `reports/leakage.md` | Every item passes or is fixed | E2 |

### Phase 3: Model, final evaluation, write-up

| ID | Owner | Task | Output | Done when | Needs |
|---|---|---|---|---|---|
| M3 | Timur | Per-unit features from *by Provider* (no volume): services/bene, standardised payment per bene and per service, markup, drug share, risk-adjusted payment | `src/features/` | Feature table per NPI × year | D2 |
| M4 | Timur | Model (method from R6) → risk score per provider | `src/model/` + ranked list | Scores produced for the test year | M3, E2 |
| M5 | Timur | SHAP: top 3 reasons per provider in the top K | Column in the ranked list | Reasons exist for every top-K row | M4 |
| E5 | Nazarii | Final eval: model vs. baselines, out-of-time, peer groups | `reports/evaluation.md` | Table with all K values filled | M4, E3, E4 |
| D5 | Jakub | One command reruns the whole pipeline end to end | `make all` / `run.py` | Works from a clean clone | D1–D4, M4 |
| M6 | Timur | Write-up + final review | `REPORT.md` | All 4 deliverables in §2 present | E5, M5, D5 |

**Critical path:** R1 → M1 → D1 → D2 → D3 → E2 → M4 → E5 → M6. If anything here slips, raise it right away.

---

## 5. Data sources

| Use | Source | Gives us |
|---|---|---|
| **Core** | [CMS Part B — by Provider](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider) + *by Provider & Service* | Per NPI (× HCPCS): specialty, state, beneficiaries, services, charges, payments |
| **Core** | [OIG LEIE](https://oig.hhs.gov/exclusions/) ([downloads](https://www.oig.hhs.gov/exclusions/leie-database-supplement-downloads/)) | Excluded providers, exclusion type + date → weak labels |
| **Core** | [NPPES NPI Registry](https://download.cms.gov/nppes/NPI_Files.html) | Taxonomy, entity type, address → peer groups + matching |
| Optional | [Part D](https://data.cms.gov/provider-summary-by-type-of-service/medicare-part-d-prescribers), [DMEPOS](https://data.cms.gov/provider-summary-by-type-of-service/medicare-durable-medical-equipment-devices-supplies), [Outpatient](https://data.cms.gov/provider-summary-by-type-of-service/medicare-outpatient-hospitals) | Extra signals, only if time is left |
| Reference | [OpenMedicare](https://www.openmedicare.us/downloads), [Kaggle set](https://www.kaggle.com/datasets/nudratabbas/healthcare-fraud-detection-dataset), [GitHub reference](https://github.com/venomez-viper/Healthcare-Fraud-Analytics) | Ideas only. **Never** used for our reported metrics |

## 6. Metrics

Proposed after research ([research/metrics.md](research/metrics.md)). We expect only ~51 test positives among ~1.3M providers, and the labels are positive-unlabelled, so the metrics that use every positive come first.

| Group | Metric | Definition / check |
|---|---|---|
| **Primary** | **ROC-AUC** | = mean percentile rank of the LEIE positives; with a 95% bootstrap CI |
| | **Recall@1%** | LEIE positives in the top 1% ÷ all LEIE positives; with a 95% CI |
| | Model vs. baseline | Paired bootstrap CI of the difference (ΔAUC, ΔRecall@1%) + a Wilcoxon test on the positives' ranks |
| **Secondary** | Recall@5%, Lift@1% / 5% | Stability check (the lift ceiling at 5% is 20×) |
| | Recall curves | Recall vs. % of providers reviewed and vs. % of payments reviewed |
| | AP, pAUC (FPR ≤ 5%) | AP flagged as unstable |
| | Hits @ 100 / 500 / 1000 | Raw counts only (expected random hits ≈ 0.04) |
| **Robustness** | Other label sets | Primary metrics on the sensitivity set (59 positives) and on all exclusion types (153) |
| | Peer groups | Descriptive only (0–3 positives per group) |
| **Data-quality gates** | Entity-match precision | Hand-checked sample (D4) |
| | Coverage | % of providers / payments with usable features (D4) |
| | Temporal leakage | Checklist passes (E4) |

Primary metrics and K are **fixed before we look at results**. Results are worded as "retrieves OIG-excluded providers", not "detects fraud". Observed precision measures exclusion retrieval; it is not automatically a lower bound on fraud precision.

## 7. Decisions (locked in M1, 7 Dec 2026)

Sources: `research/data.md` (R1–R3), `research/evaluation.md` (R4–R6), `research/metrics.md`. Concrete next steps per person: [NEXT.md](NEXT.md).

- [x] **Data years:** train = CY2022 features, labels 2023-01-01 → 2024-12-31. Test = CY2024 features, labels 2025-01-01 → **2026-10-20** (cutoff).
- [x] **LEIE snapshot:** OIG has already replaced the 2026-10-20 file with the November release, so the **label cutoff** is what's fixed, not the file.
  - Use Nazarii's saved 2026-10-20 copy if he still has it (shared privately, never committed). Otherwise use the current `UPDATED.csv` and cap labels at 2026-10-20 in E2.
  - Record the SHA-256 and `max(EXCLDATE)` in `data/raw/manifest.json`.
  - Add back reinstatements from the 2501–2610 supplements for the test window.
  - Expect test positives to be close to, but not exactly, 51.
- [x] **Fraud-relevant exclusion types:** primary = `1128a1, 1128a3, 1128b1, 1128b7, 1128aa`. `1128aa` is kept, and the report notes that its meaning isn't confirmed by OIG (32 NPIs). The R4 sensitivity set is reported as a secondary result.
- [x] **Matching:** exact NPI match only (Tier 1) for all reported numbers. Name-based matching (Tier 2) is dropped for the MVP, because it adds only about 0–5 positives (R2). D4 gate: ≥95% precision on 50 hand-checked NPI matches.
- [x] **Peer group:** specialty only (`Rndrng_Prvdr_Type`), at least 30 providers in **train**, with a national fallback by `Ent_Cd` for smaller or new specialties. Geography is handled by the `Stdzd_Amt` columns.
- [x] **MVP method:** composite robust peer z-score. Median/MAD are fitted on CY2022 only, the score is `mean(clip(z, 0))` over per-unit features, and volume stays out of the score. Isolation Forest is a sanity check only. PU learning is out.
- [x] **OpenMedicare:** not used (reference only).
- [x] **Metrics:** primary = AUC + Recall@1% with 95% bootstrap CIs, plus a paired bootstrap and a Wilcoxon test vs. each baseline. Secondary = Recall@5%, Lift, recall curves, AP. Hits at 100/500/1000 are reported as counts only.
- [x] **Scope cuts for the deadline:** no *by Provider & Service* file, no NPPES, no name matching. Peer-group metrics are descriptive only.

## 8. Risks

- **Weak labels:** LEIE ≠ fraud, so absolute precision will be low. Report **lift vs. baselines**.
- **Leakage:** excluded providers stop billing, so features must come from before the exclusion date.
- **"Expensive = risky" trap:** without peer groups, the model just flags high-volume specialties.
- **Bad matches** create fake positives. That's why D4 is a gate.
- **Tight deadline:** if behind, drop the HCPCS-level features and the optional datasets first.

## 9. Working rules

- Repo layout: `research/`, `src/{data,features,model,eval}/`, `reports/`, `data/` (git-ignored).
- Never commit raw data. Commit download scripts instead.
- Sync every 2–3 days with 3 lines each: done / next / blocked (give task IDs).
- Every reported number comes from `src/eval/`, never from a one-off notebook.
