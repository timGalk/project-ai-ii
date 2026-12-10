# Dashboard (experimental branch, not for merge)

A Streamlit view over the pipeline's outputs. It re-trains nothing and shows aggregates only.

```bash
pip install -r requirements-dashboard.txt
python run.py                      # once: produces data/processed/* and reports/*
streamlit run dashboard/app.py     # opens http://localhost:8501
```

Two pages: **Evaluation results** (tabs below) and **Simulator (Beta)**.

| Tab | Shows |
|---|---|
| Overview | Headline numbers and key findings in plain language |
| Model comparison | Excluded providers found vs review effort (zoomable), plus summary metrics |
| Replay 2025–2026 | Month-by-month replay: the 2024 rankings stay fixed while the real exclusions arrive |
| Methodology | Question, data, label definitions, the rankings compared, metrics, safeguards, limitations |
| Data and pipeline | Which pipeline outputs exist and when they were written, sources, provider groups |

**Simulator (Beta)** (`simulator_page.py`, logic in `simulator.py`): describe a hypothetical provider (specialty,
patients, services per patient, payment per service, markup, drug share, patient risk score) and see where the
frozen model ranks them among the 2024 providers, which factors move the estimate (TreeSHAP), and how the rank
changes as one factor varies. It loads the verified pickle from `python -m src.model.export` and fits peer
statistics on CY2024 exactly as `supervised_features` does; `tests/test_simulator.py` checks the model inputs match
that function exactly. Nothing is trained.

**Gates:** if the leakage audit (`src.eval.leakage`) has not passed for the current inputs, the dashboard hides every
evaluation number. The hand-checked match quality (`reports/data_quality.md`) is shown in the header.

Theme and local-only serving are set in `.streamlit/config.toml`. The numbers come from the same code as
`src.eval.compare` (cohort, rankings, pessimistic ties), so they match
`reports/evaluation.md`. The replay only reveals existing labels in date order. It is not a new evaluation, and
it must not be used to change the model.
