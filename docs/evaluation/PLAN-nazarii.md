# Nazarii — Evaluation plan (Healthcare Fraud Risk Ranking)

Source: team PLAN.pdf (Timur lead, Jakub data, Nazarii evaluation). Deadline **10 Dec 2026**. Saved 2026-11-26.

**Goal:** prove the provider risk ranking beats simple baselines, using LEIE exclusions as weak labels.

## My steps — GO now vs WAIT

| # | Task | Status | Waits on | Output |
|---|---|---|---|---|
| 1 | **R4** Which LEIE exclusion types = fraud, 1-line reason each | ✅ Drafted 26 Nov — needs M1 approval | — | research/evaluation.md §Labels |
| 2 | **R6** Methods scan (PU / Isolation Forest / peer z-score) + how GitHub ref evaluates → recommend 1 | ✅ Drafted 26 Nov — MVP = composite peer z | — | §Methods |
| 3 | **R5** Years: features / label window / out-of-time test | ✅ DRAFT 26 Nov, lock after R1 | Jakub R1 (CMS years) | §Split |
| 4 | **E1** Recall/Precision/Lift@K + peer-group version + tests | ✅ Done 26 Nov (53 tests) — move into repo | Timur M2 (repo) only for final location | src/eval/metrics.py |
| 5 | **E2** Build labels + train/test split, base rate per split | 🔴 WAIT | Jakub D3 (match) + Timur M1 (decisions) | src/eval/labels.py |
| 6 | **E3** Baselines: random, total payment, peer z-score | 🟡 Code done 26 Nov, score after E2 | E1 + E2 | reports/baselines.md |
| 7 | **E4** Leakage gate | 🟡 Checklist done 26 Nov, run after E2 | E2 | reports/leakage.md |
| 8 | **E5** Final eval: model vs baselines, out-of-time, peer groups | 🔴 WAIT | Timur M4 + E3 + E4 | reports/evaluation.md |

Critical path through me: E2 (needs D3) → E5 (needs M4). Chase Jakub on R1/D3 and Timur on M2/M1.

Team repo: https://github.com/timGalk/project-ai-ii (only PLAN.md on 26 Nov → M2 not done; eval work pushed on branch nazarii/evaluation-r4-r6-e1-e3, 28 Nov).

## Risks to raise with team
1. **Few positives:** pilot — only 10.6% of LEIE records have a usable NPI; 0/12,616 dermatologists matched. Count positives per split before locking K = 100/500/1000/1%.
2. **Survivorship bias:** current LEIE drops reinstated providers → use monthly supplements / dated snapshots for out-of-time.
3. **Small-practice skew:** pilot top-2% flags were 75% bottom-quartile volume → peer groups + volume-aware baselines.

## Parallel build (started 20:12 CET, 26 Nov; hard stop 21:20)
Five agents (R4 on Sonnet 5.5; R5, R6, E1, E3/E4 on Opus 5.5), all high effort, build steps 1, 2, 3-draft, 4, and 6/7-prep into `eval-work/`. Briefs: docs/evaluation/AGENT-BRIEFS.md.

Result: all 5 agents finished by 20:22; 86 tests pass, ruff clean. Summary: research/evaluation.md. Key risk: ~50–150 positives per split (base rate ~0.012%).
