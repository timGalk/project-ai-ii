"""D5: run the whole pipeline with one command, from a clean clone.

    pip install -r requirements.txt
    python run.py                      # primary pipeline, in order
    python run.py --include-posthoc    # also rerun the exploratory RF/workload analysis
    python run.py --list               # show the steps
    python run.py --from labels        # resume from a step (earlier outputs must exist)
    python run.py --only score         # one step
    python run.py --dry-run            # print the commands without running them

Each step is the module's own CLI (``python -m <module> ...``), run from the repo
root, so a step behaves exactly as when a person runs it by hand. The run stops at
the first failing step. Re-running is cheap: the download step skips files that
are already in ``data/raw/manifest.json`` (~1 GB on the first run). Training,
bootstrap evaluation and explanations can each take several minutes.

Order matters for the evaluation rules: E2 labels -> E4 leakage audit -> model
scores -> evaluation. Evaluation requires a current passing E4 audit.

Not in the automatic run:

* D4 (``python -m src.data.quality``): its report needs a person's hand check of
  50 matches (a private worksheet), so it is run by hand.
* Post-hoc RF/workload analysis: use ``--include-posthoc`` or ``--only posthoc``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Step:
    name: str
    module: str
    args: tuple[str, ...] = ()
    what: str = ""

    def command(self) -> list[str]:
        return [sys.executable, "-m", self.module, *self.args]


STEPS = (
    Step("download", "src.data.download", what="D1: Part B CY2022/CY2024 CSVs, LEIE + reinstatements -> data/raw/"),
    Step("clean", "src.data.clean", what="D2: data/processed/partb.parquet"),
    Step("match", "src.data.match", what="D3: data/processed/labels_raw.parquet + reports/d3_match_counts.md"),
    Step("labels", "src.eval.labels", what="E2: train/test label splits in data/processed/"),
    Step("leakage", "src.eval.leakage", what="E4: reports/leakage.md (must PASS before any test number)"),
    Step("supervised", "src.model.supervised", what="train-only CV -> supervised test scores + reports/supervised_cv.md"),
    Step("score", "src.model.peer_z", what="M3 features + M4 peer z-score -> data/processed/scores_2024.parquet"),
    Step("score-train-peers", "src.model.peer_z",
         ("--peer-year", "train", "--out", "data/processed/scores_2024_trainpeers.parquet"),
         what="sensitivity comparator using CY2022 peer statistics"),
    Step(
        "baselines",
        "src.eval.run_baselines",
        ("--train-positive-policy", "not_applicable"),
        what="E3: reports/baselines.md",
    ),
    Step("evaluate", "src.eval.compare", what="E5: reports/evaluation.md"),
    Step("explain", "src.model.explain", what="M5: private top list + reports/top_list_reasons.md"),
    Step("figures", "src.eval.figures", what="reports/figures/recall_curves.png"),
)

POSTHOC = Step("posthoc", "src.eval.posthoc", what="exploratory RF and recall/workload calibration")


def select(steps: tuple[Step, ...], start: str | None = None, stop: str | None = None, only: str | None = None):
    """The steps to run: all, ``only`` one, or the range ``start``..``stop`` (inclusive)."""
    names = [s.name for s in steps]
    for n in (start, stop, only):
        if n is not None and n not in names:
            raise SystemExit(f"unknown step {n!r}; steps: {', '.join(names)}")
    if only is not None:
        return [steps[names.index(only)]]
    i = names.index(start) if start else 0
    j = names.index(stop) if stop else len(steps) - 1
    if i > j:
        raise SystemExit(f"--from {start} comes after --to {stop}")
    return list(steps[i : j + 1])


def missing_modules(steps: list[Step]) -> list[Step]:
    missing = []
    for step in steps:
        try:
            found = importlib.util.find_spec(step.module)
        except ModuleNotFoundError:
            found = None
        if found is None:
            missing.append(step)
    return missing


def run(steps: list[Step], dry_run: bool = False, runner=subprocess.run) -> int:
    missing = missing_modules(steps)
    if missing:
        print("Cannot run: these steps' code is not on this branch yet:", file=sys.stderr)
        for s in missing:
            print(f"  {s.name}: {s.module} ({s.what})", file=sys.stderr)
        print("Merge it first, or run the earlier steps with --to.", file=sys.stderr)
        return 2

    # Fail before training if a later report's dependency is absent.
    # A dry run only inspects the command plan.
    if not dry_run:
        dependencies = set()
        if any(s.module.startswith("src.") for s in steps):
            dependencies.update(("numpy", "pandas", "pyarrow", "sklearn", "scipy"))
        if any(s.module == "src.model.explain" for s in steps):
            dependencies.add("shap")
        if any(s.module == "src.eval.figures" for s in steps):
            dependencies.add("matplotlib")
        absent = sorted(name for name in dependencies if importlib.util.find_spec(name) is None)
        if absent:
            print(f"Missing dependencies: {', '.join(absent)}. Install requirements.txt before running.", file=sys.stderr)
            return 2

    total = time.monotonic()
    for k, s in enumerate(steps, 1):
        cmd = s.command()
        print(f"\n=== [{k}/{len(steps)}] {s.name}: {s.what}\n$ {' '.join(['python', *cmd[1:]])}", flush=True)
        if dry_run:
            continue
        t = time.monotonic()
        # Unbuffered, so a step's progress shows up live even when output goes to a log file.
        code = runner(cmd, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
        if code != 0:
            print(f"\n*** step {s.name!r} failed (exit {code}); fix it, then: python run.py --from {s.name}", file=sys.stderr)
            return code
        print(f"--- {s.name} done in {time.monotonic() - t:,.0f}s", flush=True)
    if not dry_run:
        print(f"\nAll {len(steps)} steps done in {time.monotonic() - total:,.0f}s.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    p.add_argument("--from", dest="start", metavar="STEP", help="first step to run")
    p.add_argument("--to", dest="stop", metavar="STEP", help="last step to run")
    p.add_argument("--only", metavar="STEP", help="run just this step")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("--include-posthoc", action="store_true", help="append the exploratory RF/workload analysis")
    a = p.parse_args(argv)
    if a.only and (a.start or a.stop):
        p.error("--only cannot be combined with --from/--to")
    steps = (*STEPS, POSTHOC) if a.include_posthoc or "posthoc" in (a.only, a.start, a.stop) else STEPS
    if a.list:
        for s in steps:
            flag = "" if importlib.util.find_spec(s.module) else "   [not on this branch yet]"
            print(f"{s.name:10s} python -m {' '.join([s.module, *s.args])}{flag}\n{'':10s} {s.what}")
        return 0
    return run(select(steps, a.start, a.stop, a.only), a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
