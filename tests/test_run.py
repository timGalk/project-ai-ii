"""Tests for run.py (D5): step selection, ordering, failure handling. Nothing real is executed."""

import subprocess
import sys

import pytest

import run


class FakeRunner:
    def __init__(self, fail_at=None):
        self.calls, self.fail_at = [], fail_at

    def __call__(self, cmd, cwd, env):
        assert env["PYTHONUNBUFFERED"] == "1"
        self.calls.append(cmd[2])  # module name
        return subprocess.CompletedProcess(cmd, 1 if cmd[2] == self.fail_at else 0)


STEPS = tuple(run.Step(n, m) for n, m in (("a", "json"), ("b", "csv"), ("c", "math")))


def test_pipeline_order_and_gates():
    names = [s.name for s in run.STEPS]
    # Evaluation rules: labels before the leakage audit, audit before any test-set scoring.
    for scorer in ("supervised", "score", "score-train-peers"):
        assert names.index("labels") < names.index("leakage") < names.index(scorer) < names.index("evaluate")
    assert names.index("evaluate") < names.index("explain") < names.index("figures")
    assert "posthoc" not in names


def test_posthoc_is_explicit_and_resume_includes_it(monkeypatch):
    seen = []
    monkeypatch.setattr(run, "run", lambda steps, dry_run: seen.extend(s.name for s in steps) or 0)
    assert run.main(["--include-posthoc"]) == 0
    assert seen[-1] == "posthoc" and "evaluate" in seen
    seen.clear()
    assert run.main(["--only", "posthoc"]) == 0
    assert seen == ["posthoc"]


def test_every_reported_score_variant_has_a_pipeline_step():
    steps = {s.name: s for s in run.STEPS}
    assert steps["supervised"].module == "src.model.supervised"
    assert "data/processed/scores_2024_trainpeers.parquet" in steps["score-train-peers"].args
    assert steps["evaluate"].module == "src.eval.compare"


def test_select():
    assert [s.name for s in run.select(STEPS)] == ["a", "b", "c"]
    assert [s.name for s in run.select(STEPS, start="b")] == ["b", "c"]
    assert [s.name for s in run.select(STEPS, stop="b")] == ["a", "b"]
    assert [s.name for s in run.select(STEPS, only="c")] == ["c"]
    with pytest.raises(SystemExit, match="unknown step"):
        run.select(STEPS, only="nope")
    with pytest.raises(SystemExit, match="comes after"):
        run.select(STEPS, start="c", stop="a")


def test_runs_in_order_and_stops_at_first_failure():
    r = FakeRunner()
    assert run.run(list(STEPS), runner=r) == 0
    assert r.calls == ["json", "csv", "math"]

    r = FakeRunner(fail_at="csv")
    assert run.run(list(STEPS), runner=r) == 1
    assert r.calls == ["json", "csv"]  # "math" never ran


def test_dry_run_executes_nothing(capsys):
    r = FakeRunner()
    assert run.run(list(STEPS), dry_run=True, runner=r) == 0
    assert r.calls == []
    assert "python -m csv" in capsys.readouterr().out


def test_missing_module_blocks_before_anything_runs(capsys):
    r = FakeRunner()
    steps = [*STEPS, run.Step("e5", "src.eval.not_written_yet", what="E5")]
    assert run.run(steps, runner=r) == 2
    assert r.calls == []
    assert "src.eval.not_written_yet" in capsys.readouterr().err

    assert run.run([run.Step("missing", "nonexistent_parent.child")], runner=r) == 2


def test_command_uses_current_interpreter():
    assert run.Step("x", "src.data.clean", ("--flag",)).command() == [sys.executable, "-m", "src.data.clean", "--flag"]


def test_missing_shap_blocks_pipeline_before_training(monkeypatch, capsys):
    find_spec = run.importlib.util.find_spec
    monkeypatch.setattr(run.importlib.util, "find_spec", lambda name: None if name == "shap" else find_spec(name))
    runner = FakeRunner()
    assert run.run(list(run.STEPS), runner=runner) == 2
    assert runner.calls == []
    assert "Missing dependencies: shap" in capsys.readouterr().err


def test_cli_list_and_only_conflict(capsys):
    assert run.main(["--list"]) == 0
    assert "download" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run.main(["--only", "clean", "--from", "download"])
