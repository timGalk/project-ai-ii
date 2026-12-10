"""Tests for the dashboard's data layer (no Streamlit needed)."""

import json

import numpy as np
import pandas as pd
import pytest

from dashboard import data


def test_first_exclusion_dates_uses_window_codes_and_earliest():
    events = pd.DataFrame({
        "npi": ["1000000001", "1000000001", "1000000002", "1000000003", "1000000004"],
        "excl_date": pd.to_datetime(["2025-06-01", "2025-03-01", "2024-12-31", "2025-02-01", "2025-04-01"]),
        "excl_type": ["1128a1", " 1128B7 ", "1128a1", "1128b4", "1128a1"],
    })
    npis = pd.Series(["1000000001", "1000000002", "1000000003", "1000000004", "1000000005"])
    got = data.first_exclusion_dates(events, npis, ["1128a1", "1128b7"], "2025-01-01", "2026-10-20")
    assert got.iloc[0] == pd.Timestamp("2025-03-01")  # earliest, after code normalisation
    assert pd.isna(got.iloc[1])                       # before the window
    assert pd.isna(got.iloc[2])                       # code not in the label set
    assert got.iloc[3] == pd.Timestamp("2025-04-01")
    assert pd.isna(got.iloc[4])                       # no event


def test_replay_counts_cumulative_and_flagged():
    y = np.array([1, 1, 1, 0, 0])
    dates = np.array(["2025-01-15", "2025-02-10", "2025-02-20", "NaT", "NaT"], dtype="datetime64[ns]")
    flags = {"Model": np.array([True, False, True, True, False])}
    rp = data.replay(dates, y, flags, 0.05, "2025-01-01", "2025-03-31")
    assert list(rp["Excluded so far"]) == [1, 3, 3]
    assert list(rp["New this month"]) == [1, 2, 0]
    assert list(rp["Model"]) == [1, 2, 2]
    assert rp[data.RANDOM].tolist() == pytest.approx([0.05, 0.15, 0.15])


def test_replay_last_month_is_cut_at_window_end():
    y = np.array([1, 1])
    dates = np.array(["2026-10-20", "2026-10-25"], dtype="datetime64[ns]")  # second is after the window
    rp = data.replay(dates, y, {}, 0.01, "2026-10-01", "2026-10-20")
    assert rp["Excluded so far"].tolist() == [1]


def _cohort(scores, y):
    y = np.asarray(y)
    s = pd.Series(scores, dtype="float64")
    return data.Cohort("primary", y, np.full(len(y), np.datetime64("NaT", "ns")),
                       {name: s for name in data.SERIES})


def test_flagged_takes_top_share_with_pessimistic_ties():
    # 10 providers, budget 20% -> k = 2. Three tie on the top score; the positive goes last within the tie.
    c = _cohort([5, 5, 5, 1, 1, 1, 1, 1, 1, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    mask = data.flagged(c, 0.20)["Trained model"]
    assert mask.sum() == 2
    assert not mask[0]


def test_curves_are_monotone_and_end_at_full_recall():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.05).astype(int)
    c = _cohort(rng.random(500) + y, y)
    cv = data.curves(c, max_share=1.0, points=50)
    for _, g in cv.groupby("Ranking"):
        r = g.sort_values("share")["recall"].to_numpy()
        assert (np.diff(r) >= -1e-12).all()
        assert r[-1] == pytest.approx(1.0)


def test_metrics_table_has_every_series_and_random_row():
    rng = np.random.default_rng(1)
    y = (rng.random(1000) < 0.05).astype(int)
    t = data.metrics_table(_cohort(rng.random(1000) + y, y))
    assert t["Ranking"].tolist() == [*data.SERIES.values(), data.RANDOM]
    assert t.loc[0, "AUC"] > 0.5


def test_sources_groups_reinstatement_files(tmp_path):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps({
        "files": {"leie_UPDATED.csv": {"bytes": 2_000_000, "fetched_at": "2026-12-08T15:00:00Z"},
                  "leie_rein/2501rein.csv": {"bytes": 1_000, "fetched_at": "2026-12-08T15:01:00Z"},
                  "leie_rein/2502rein.csv": {"bytes": 1_000, "fetched_at": "2026-12-08T15:02:00Z"}},
        "leie": {"rows": 10, "max_excldate": "2026-11-19"}}))
    df, leie = data.sources(tmp_path)
    assert df["File"].tolist() == ["leie_UPDATED.csv", "leie_rein/ (2 monthly files)"]
    assert df.loc[1, "Fetched (UTC)"] == "2026-12-08T15:02:00Z"
    assert leie["max_excldate"] == "2026-11-19"


def test_quality_status_reads_gate_line(tmp_path):
    (tmp_path / "data_quality.md").write_text(
        "# D4\n\n**Gate (match precision >= 95%): PASS**: 50/50 = 100.0% (exact 95% CI 92.9% to 100.0%).\n")
    q = data.quality_status(tmp_path)
    assert (q.passed, q.correct, q.checked, q.ci_low, q.ci_high) == (True, 50, 50, 92.9, 100.0)
    (tmp_path / "data_quality.md").write_text("**Gate (match precision >= 95%): FAIL**: 45/50 = 90.0%\n")
    q = data.quality_status(tmp_path)
    assert (q.passed, q.correct, q.ci_low) == (False, 45, None)
    assert data.quality_status(tmp_path / "missing") is None


def test_pipeline_status_marks_missing(tmp_path):
    ps = data.pipeline_status(tmp_path)
    assert not ps["Present"].any()
    assert (ps["Last written (UTC)"] == "—").all()


def test_confusion_counts_add_up():
    c = _cohort([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], [1, 0, 1, 0, 0, 0, 0, 0, 1, 0])
    m = data.confusion(c, 0.30, "Trained model")  # top 3 reviewed
    assert m == {"reviewed": 3, "tp": 2, "fp": 1, "fn": 1, "tn": 6}


def test_effort_to_find_counts_providers_until_target_share():
    # positives at ranks 1, 3 and 9 (1-based); 50% of 3 positives -> need 2 -> 3 providers
    c = _cohort([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], [1, 0, 1, 0, 0, 0, 0, 0, 1, 0])
    e = data.effort_to_find(c, targets=(0.25, 0.5, 1.0)).set_index("Method")
    assert e.loc["Trained model"].tolist() == [1, 3, 9]
    assert e.loc[data.RANDOM, 1.0] == round(3 * 11 / 4)
