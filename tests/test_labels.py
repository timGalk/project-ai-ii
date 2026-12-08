"""Synthetic D2/D3 inputs for the E2 cohort and label rules."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.eval.labels import build_split, write_splits

CONFIG = Path(__file__).resolve().parents[1] / "eval_config.json"
NPIS = [str(1000000000 + n) for n in range(10)]


@pytest.fixture
def inputs():
    partb = pd.DataFrame({
        "Rndrng_NPI": NPIS[:9] + [NPIS[0], NPIS[7]],
        "year": [2024] * 9 + [2022, 2022],
    })
    labels = pd.DataFrame(
        [
            (NPIS[0], "2025-01-01", "1128a1", "2025-04-01"),
            (NPIS[0], "2025-01-01", "1128a1", None),
            (NPIS[1], "2026-10-20", "1128a3", None),
            (NPIS[2], "2026-10-21", "1128a1", None),
            (NPIS[3], "2024-12-31", "1128b4", "2025-02-01"),
            (NPIS[3], "2025-01-01", "1128a1", None),
            (NPIS[4], "2025-06-01", "brch cia", None),
            (NPIS[5], "2025-05-01", "1128b4", None),
            (NPIS[7], "2024-12-31", "1128a1", None),
            (NPIS[8], "2022-01-01", "1128a1", "2023-01-01"),
            (NPIS[9], "2025-01-01", "1128a1", None),
        ],
        columns=["npi", "excl_date", "excl_type", "rein_date"],
    ).assign(match_method="npi")
    labels["excl_date"] = pd.to_datetime(labels["excl_date"])
    labels["rein_date"] = pd.to_datetime(labels["rein_date"])
    return partb, labels


def test_inclusive_window_cutoff_prior_exclusions_and_deduplication(inputs):
    partb, events = inputs
    result = build_split(partb, events, 2024, "2025-01-01", "2026-12-31", ["1128a1", "1128a3"])
    assert result.columns.tolist() == ["npi", "feature_year", "y"]
    assert result["feature_year"].tolist() == [2024] * 6
    assert result["y"].dtype == "int8"
    assert dict(zip(result["npi"], result["y"], strict=True)) == {
        NPIS[0]: 1, NPIS[1]: 1, NPIS[2]: 0, NPIS[4]: 0, NPIS[5]: 0, NPIS[6]: 0,
    }


def test_provider_label_belongs_to_a_year(inputs):
    result = build_split(*inputs, 2022, "2023-01-01", "2024-12-31", ["1128a1"])
    assert dict(zip(result["npi"], result["y"], strict=True)) == {NPIS[0]: 0, NPIS[7]: 1}


def test_unexpected_match_method_fails(inputs):
    partb, events = inputs
    events.loc[0, "match_method"] = "name"
    with pytest.raises(ValueError, match="NPI-only"):
        build_split(partb, events, 2024, "2025-01-01", "2026-10-20", ["1128a1"])


def test_rejects_missing_dates_and_duplicate_provider_year_rows(inputs):
    partb, events = inputs
    second_partb = pd.concat([partb, partb.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        build_split(second_partb, events, 2024, "2025-01-01", "2026-10-20", ["1128a1"])
    events.loc[0, "excl_date"] = pd.NaT
    with pytest.raises(ValueError, match="excl_date"):
        build_split(partb, events, 2024, "2025-01-01", "2026-10-20", ["1128a1"])


@pytest.mark.parametrize(("start", "end"), [
    ("2024-12-31", "2025-01-01"),
    ("2025-01-01", "2024-12-31"),
    ("2026-10-21", "2026-12-31"),
])
def test_rejects_invalid_or_leaky_windows(inputs, start, end):
    with pytest.raises(ValueError, match="label window"):
        build_split(*inputs, 2024, start, end, ["1128a1"])


def test_frozen_config_and_parquet_handoff(tmp_path, inputs):
    partb, events = inputs
    partb_path = tmp_path / "partb.parquet"
    events_path = tmp_path / "labels_raw.parquet"
    out = tmp_path / "splits"
    partb.to_parquet(partb_path, index=False)
    events.to_parquet(events_path, index=False)
    write_splits(partb_path, events_path, CONFIG, out)
    assert sorted(p.name for p in out.glob("*.parquet")) == [
        "labels_test_primary.parquet", "labels_test_sensitivity.parquet",
        "labels_train_primary.parquet", "labels_train_sensitivity.parquet",
    ]
    primary = pd.read_parquet(out / "labels_test_primary.parquet").set_index("npi")
    sensitivity = pd.read_parquet(out / "labels_test_sensitivity.parquet").set_index("npi")
    pd.testing.assert_index_equal(primary.index, sensitivity.index)
    assert (primary.loc[NPIS[4], "y"], sensitivity.loc[NPIS[4], "y"]) == (0, 1)
    assert set(primary.index[primary["y"] == 1]) == {NPIS[0], NPIS[1]}
    counts = pd.read_csv(out / "labels_summary.csv").set_index(["split", "label_set"])
    test_primary = counts.loc[("test", "primary")]
    assert test_primary["prior_exclusions_removed"] == 3
    assert test_primary["base_rate"] == pytest.approx(2 / 6)

    config = json.loads(CONFIG.read_text())
    assert config["label_cutoff"] == "2026-10-20"
    assert config["splits"] == {
        "train": {"feature_year": 2022, "label_start": "2023-01-01", "label_end": "2024-12-31"},
        "test": {"feature_year": 2024, "label_start": "2025-01-01", "label_end": "2026-10-20"},
    }
    assert config["K"] == [0.01, 0.05]
    assert config["hit_counts"] == [100, 500, 1000]
    assert set(config["label_sets"]["primary"]) == {
        "1128a1", "1128a3", "1128b1", "1128b7", "1128aa",
    }
    assert set(config["label_sets"]["sensitivity"]) - set(config["label_sets"]["primary"]) == {
        "1128b2", "1128b3", "1128b5", "1128b6", "1128b8", "1128b15", "1128b16",
        "1128a4", "brch sa", "brch cia",
    }


def test_failed_second_split_leaves_previous_outputs_intact(tmp_path, inputs):
    partb, events = inputs
    partb_path = tmp_path / "partb.parquet"
    events_path = tmp_path / "labels_raw.parquet"
    out = tmp_path / "splits"
    partb.to_parquet(partb_path, index=False)
    events.to_parquet(events_path, index=False)
    write_splits(partb_path, events_path, CONFIG, out)
    previous = {path.name: path.read_bytes() for path in out.iterdir()}

    partb.loc[partb["year"].eq(2022)].to_parquet(partb_path, index=False)
    with pytest.raises(ValueError, match="no providers for CY2024"):
        write_splits(partb_path, events_path, CONFIG, out)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == previous
