"""Save the frozen supervised model as a pickle, verified against the saved test scores.

    python -m src.model.export        # after src.model.supervised

``src.model.supervised`` chooses the model by train-only CV, refits it on the train
year and writes only the CY2024 scores. This script refits the **already chosen**
candidate the same way (no CV, no test labels) and saves it, but only if its CY2024
scores are identical to ``scores_2024_supervised.parquet``. So the pickle is
provably the model behind the reported numbers.

It is a separate module on purpose: ``src/model/supervised.py`` is fingerprinted by
the E4 leakage audit, and changing it would invalidate the audit.

Output (under ``data/``, never committed): ``data/models/supervised_<name>.pkl`` and a
``.json`` with the metadata. Load with ``joblib.load``. A pickle runs code when
loaded: only load files you produced yourself, with the same scikit-learn version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from src.features.build import NPI_COL, YEAR_COL, build_features
from src.model.supervised import CANDIDATES, supervised_features, training_data


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(model, X_test: pd.DataFrame, saved: pd.DataFrame) -> float:
    """Largest absolute gap between the model's scores and the saved ones (inf if the NPIs differ)."""
    saved = saved.assign(**{NPI_COL: saved[NPI_COL].astype("string")}).set_index(NPI_COL)["score"]
    if len(saved) != len(X_test) or not saved.index.isin(X_test.index.astype("string")).all():
        return float("inf")
    fresh = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index.astype("string"))
    return float(np.max(np.abs(fresh.to_numpy() - saved.reindex(fresh.index).to_numpy())))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Save the frozen supervised model as a verified pickle.")
    ap.add_argument("--partb", type=Path, default=Path("data/processed/partb.parquet"))
    ap.add_argument("--labels", type=Path, default=Path("data/processed/labels_train_primary.parquet"))
    ap.add_argument("--scores", type=Path, default=Path("data/processed/scores_2024_supervised.parquet"))
    ap.add_argument("--train-year", type=int, default=2022)
    ap.add_argument("--test-year", type=int, default=2024)
    ap.add_argument("--out-dir", type=Path, default=Path("data/models"))
    args = ap.parse_args(argv)

    saved = pd.read_parquet(args.scores)
    names = saved["model"].unique()
    if len(names) != 1 or names[0] not in CANDIDATES:
        raise SystemExit(f"{args.scores} does not name exactly one known candidate: {list(names)}")
    name = str(names[0])

    partb = pd.read_parquet(args.partb)
    X_train, y = training_data(partb, pd.read_parquet(args.labels), args.train_year)
    model = clone(CANDIDATES[name]).fit(X_train, y)
    X_test = supervised_features(build_features(partb[partb[YEAR_COL] == args.test_year]))

    gap = verify(model, X_test, saved)
    if gap > 0:
        raise SystemExit(f"refit does not reproduce {args.scores} (max gap {gap:.3g}); not saving")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pkl = args.out_dir / f"supervised_{name}.pkl"
    joblib.dump(model, pkl)
    reloaded = joblib.load(pkl)
    if verify(reloaded, X_test, saved) > 0:
        raise SystemExit(f"{pkl} does not reproduce the saved scores after reloading")

    meta = {
        "model": name,
        "estimator": repr(model),
        "features": list(X_train.columns),
        "train_year": args.train_year,
        "train_providers": len(y),
        "train_positives": int(y.sum()),
        "label_file": str(args.labels),
        "verified_against": str(args.scores),
        "max_score_gap": gap,
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
        "partb_sha256": _sha256(args.partb),
        "pkl_sha256": _sha256(pkl),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pkl.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {pkl} ({pkl.stat().st_size / 1e3:.0f} kB), verified on {len(X_test):,} CY{args.test_year} "
          f"providers (max score gap {gap})")


if __name__ == "__main__":
    main()
