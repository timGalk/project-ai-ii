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
    assert names == ["download", "clean", "match", "labels", "leakage", "score", "baselines"]
    # Evaluation rules: labels before the leakage audit, audit before any test-set scoring.
    assert names.index("labels") < names.index("leakage") < names.index("score") < names.index("baselines")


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


def test_command_uses_current_interpreter():
    assert run.Step("x", "src.data.clean", ("--flag",)).command() == [sys.executable, "-m", "src.data.clean", "--flag"]


def test_cli_list_and_only_conflict(capsys):
    assert run.main(["--list"]) == 0
    assert "download" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run.main(["--only", "clean", "--from", "download"])
