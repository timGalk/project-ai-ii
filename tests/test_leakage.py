"""Final-protocol checks and stale-audit protection (no external data)."""

import json
from pathlib import Path

import pytest

from src.eval.leakage import AUDIT_VERSION, frozen_config_ok, require_passed_audit


def test_frozen_protocol_rejects_metric_and_label_changes():
    cfg = json.loads((Path(__file__).parents[1] / "eval_config.json").read_text())
    assert frozen_config_ok(cfg)
    cfg["K"] = [0.02, 0.05]
    assert not frozen_config_ok(cfg)
    cfg["K"] = [0.01, 0.05]
    cfg["label_sets"]["primary"].append("1128a4")
    assert not frozen_config_ok(cfg)


def test_evaluation_blocks_missing_failed_and_stale_audits(tmp_path, monkeypatch):
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    status_path = tmp_path / "reports/leakage_status.json"
    status_path.parent.mkdir()
    with pytest.raises(SystemExit, match="missing"):
        require_passed_audit(processed)
    status = {"status": "FAIL", "audit_version": AUDIT_VERSION, "input_sha256": {"input": "abc"}}
    status_path.write_text(json.dumps(status))
    with pytest.raises(SystemExit, match="not passed"):
        require_passed_audit(processed)
    status["status"] = "PASS"
    status_path.write_text(json.dumps(status))
    monkeypatch.setattr("src.eval.leakage.input_fingerprints", lambda root: {"input": "abc"})
    assert require_passed_audit(processed)["status"] == "PASS"
    monkeypatch.setattr("src.eval.leakage.input_fingerprints", lambda root: {"input": "changed"})
    with pytest.raises(SystemExit, match="stale"):
        require_passed_audit(processed)


def test_final_comparison_requires_audit_before_reading_scores(tmp_path):
    from src.eval.compare import main

    with pytest.raises(SystemExit, match="audit missing"):
        main(["--processed", str(tmp_path / "data/processed")])
