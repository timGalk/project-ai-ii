# Agent briefs — parallel build, 26 Nov 2026 20:30 CET

> Historical record of the 26 Nov build briefs. Work was done in a local `eval-work/` folder; its contents now live at the repo root (`research/`, `src/eval/`, `tests/`, `reports/`), and these planning notes in `docs/evaluation/`.

Shared context for every agent (paste into each prompt):
- FIRST: `cd /Users/nazariizavhorodnii/Documents/Codex/Projects/healthcare-fraud-detector` (project root). All relative paths below are from this root; run every command from it.
- Scaffold already exists — DO NOT edit: eval-work/src/__init__.py, eval-work/src/eval/__init__.py, eval-work/conftest.py (puts eval-work/ on sys.path so tests `from src.eval.metrics import ...`), eval-work/tests/test_scaffold.py.
- HARD DEADLINE: finish by **21:05 CET, 26 Nov 2026**. Check the time with `date` as you work. At 21:00, stop exploring, write your output file with what you have, and mark any unfinished parts "TODO". A partial file on disk beats a perfect one never written. Write your output file early and update it as you go.
- Team repo: https://github.com/timGalk/project-ai-ii (private, main has only PLAN.md as of 26 Nov; Timur's M2 skeleton not done). Do NOT clone-push, branch, or open PRs there; work only in eval-work/, which mirrors the planned layout for later moving.
- Project: AI2 lab "Healthcare Fraud Risk Ranking". Rank Medicare providers (CMS Part B) by fraud risk; OIG LEIE exclusions = weak labels; deadline 10 Dec 2026. Nazarii owns evaluation. Team plan: /Users/nazariizavhorodnii/Downloads/PLAN.pdf. Nazarii's plan: eval-work/PLAN-nazarii.md.
- Project root: /Users/nazariizavhorodnii/Documents/Codex/Projects/healthcare-fraud-detector. Earlier pilot (read-only for you): README.md, experiment.py, results/*.json, data/leie_snapshot.csv (current LEIE, 84,093 rows), data/providers_2024.csv (2024 Dermatology, 12,616 NPIs), docs/dataset-shortlist.md.
- Pilot facts: only 8,924/84,093 (10.6%) LEIE rows have a usable NPI; 0 exact NPI matches in the dermatology cohort; current LEIE drops reinstated providers (survivorship bias); top-2% flags skewed to small practices.
- Rules: write ONLY your own output files listed below, inside eval-work/. Do not edit existing files outside eval-work/. No git commit/push. Do not message anyone. No bulk downloads (small HTTP/API checks are fine). Python: use `uv run --with <pkgs> python ...` (no shared venv). Research docs: 1 page max, findings + one recommendation, cite sources with URLs, mark anything unverified as unverified. Final report to me: files written, key result, open questions, anything blocked.

## R4 — Label definition
Model: **sonnet**, effort high.
Output: eval-work/research/evaluation_labels.md
List every LEIE exclusion type (EXCLTYPE codes, e.g. 1128a1, 1128a3, 1128b7 ...) from the official OIG authorities page (https://oig.hhs.gov/exclusions/authorities.asp or current equivalent). Table: code | meaning | fraud-relevant? (yes / no / sensitivity-only) | 1-line reason | count in data/leie_snapshot.csv | count with usable NPI. Recommend a primary label set and one broader sensitivity variant.

## R6 — Methods scan
Model: **opus**, effort high.
Output: eval-work/research/evaluation_methods.md
Compare PU learning, Isolation Forest, peer-group z-score for an MVP ranking under weak, sparse LEIE labels and a 10 Dec deadline: data needs, explainability (SHAP fit), risk of "expensive = risky", effort. Read how https://github.com/venomez-viper/Healthcare-Fraud-Analytics evaluates (labels, metrics, leakage) and note what to copy/avoid. Use pilot results in results/comparison.json. Recommend ONE method for the MVP with reasons.

## R5 — Label timing + split (DRAFT, pending Jakub's R1)
Model: **opus**, effort high.
Output: eval-work/research/evaluation_split.md
Verify which CMS Part B by-Provider years exist on data.cms.gov (small API checks). Check how far back LEIE monthly supplement files go (https://oig.hhs.gov/exclusions/leie-database-supplement-downloads/). Count snapshot exclusions (all, and with usable NPI) by EXCLDATE year. Propose concrete years: feature year(s) t, label window (exclusions after t, with a gap/lag), out-of-time test year; explain why there is no leakage (features before exclusion date; excluded providers stop billing). Estimate positives per split. Header must say "DRAFT — confirm against Jakub's R1".

## E1 — Metrics
Model: **opus**, effort high.
Outputs: eval-work/src/eval/metrics.py, eval-work/tests/test_metrics.py
Functions over (scores, labels[, groups]): recall_at_k, precision_at_k, lift_at_k (precision@K / base rate), K as int or fraction ("top 1%" = 0.01 → ceil), a summary for K = 100, 500, 1000, 1%; peer-group version (per group, skip groups below min_size or with 0 positives, report skipped). Deterministic tie-breaking (documented). Zero positives → NaN, not crash. Tests: hand-computed toy examples, ties, K > n, zero positives, group skipping. Must pass `uv run --with numpy,pandas,pytest pytest eval-work/tests/test_metrics.py -q` and `uv run --with ruff ruff check eval-work`.

## E3 — baseline code + E4 checklist (prep)
Model: **opus**, effort high.
Outputs: eval-work/src/eval/baselines.py, eval-work/tests/test_baselines.py, eval-work/reports/leakage_checklist.md
Baselines returning a score per NPI: random (seeded), total Medicare payment, peer-group z-score of a chosen column within a group key (specialty or specialty×state; robust option with median/MAD; min group size). Tests on toy data only. Do NOT create or edit metrics.py (E1 owns it). Checklist: concrete leakage items to check once labels exist (feature year < exclusion date, no post-exclusion billing used, split by time not random, preprocessing fit on train only, no LEIE-derived features, NPPES snapshot date, K fixed before results, reinstatement/survivorship, duplicate NPIs across splits) each with how to test it. Must pass pytest + ruff as in E1 (tests/test_baselines.py only).

## After all agents finish (main session)
Merge R4, R5, R6 into eval-work/research/evaluation.md (§Labels, §Split, §Methods); run all tests + ruff; save summary to Obsidian vault + hot.md; report to Nazarii with Done / Need from you / Next step.
