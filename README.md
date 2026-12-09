# Healthcare provider exclusion-risk ranking

AI2 project by Timur Halkin, Jakub Gruszka and Nazarii Zavhorodnii. The pipeline
ranks Medicare Part B providers using CMS billing features and evaluates retrieval
of OIG-excluded providers. Exclusion is a weak label, not a confirmed fraud verdict.

The primary experiment uses CY2022 billing and 2023–24 exclusions for training,
then CY2024 billing and exclusions through 20 October 2026 for testing. Candidate
selection uses train-year CV. The frozen gradient-boosted model achieved test AUC
0.700 but retrieved only 1 of 51 positives in the top 1%; see [REPORT.md](REPORT.md).

## Run

Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --dry-run
python run.py
python -m pytest -q
```

The default chain downloads inputs, cleans and matches them, builds labels, audits
leakage, trains the supervised model, scores both peer-statistic variants, evaluates
baselines and models, explains the eligible top 1%, and produces the recall figure.
Missing dependencies are checked before execution. Training and evaluation can
take several minutes each. Raw data and provider-level outputs are git-ignored.

```bash
python run.py --list
python run.py --from leakage             # resume with existing processed data
python run.py --only evaluate            # existing scores + current passing audit
python run.py --only figures
python run.py --include-posthoc          # append exploratory RF/workload analysis
python run.py --only posthoc             # rerun only that optional analysis
```

The original model choice and evaluation protocol stay fixed. Rerunning the same
test is a reproducibility check, not an independent experiment or permission to
tune against its results. The post-hoc workload calibration has **no established
finite-sample recall guarantee**.

## Data provenance and quality

The original run used CMS CY2022/CY2024 CSVs, the November 2026 LEIE snapshot, and
22 reinstatement supplements (2501–2610). `data/raw/manifest.json` records hashes.
The LEIE download URL changes over time: exact historical reproduction requires
the original inputs, not merely applying the old date cutoff to a new snapshot.
The downloader reuses files already recorded locally unless `--force` is supplied.

The manual NPI-match check is separate from the automated pipeline:

```bash
python -m src.data.quality sample
# A reviewer fills verdicts in data/interim/d4/match_check.csv.
python -m src.data.quality report
```

The committed D4 report records the original 50/50 manual matches. Its private
worksheet is not included in this checkout, so that finding has not been
independently reverified during integration. Automatic name suggestions must not
be represented as human review. Coverage in that report describes the five peer
ratios; the supervised model has additional inputs, including drug share with
missing values handled by the estimator or fold-fitted imputer.

E4 reconstructs labels, checks the frozen config, verifies reinstatement files,
and checks training-input isolation. Specialty peer statistics deliberately use
same-year features, including validation-fold features before CV splitting. This
is label-free transductive batch normalization, not strictly inductive preprocessing.
Evaluation, figures, explanations and post-hoc analysis require a passing audit
whose SHA-256 fingerprints still match the processed inputs and relevant code.

## Outputs

| File | Purpose |
|---|---|
| `REPORT.md` | Final narrative and limitations |
| `reports/supervised_cv.md` | Train-year candidate comparison |
| `reports/leakage.md` | Current E4 audit and evidence |
| `reports/evaluation.md` | Primary and sensitivity results, paired intervals |
| `reports/top_list_reasons.md` | Aggregate SHAP reasons |
| `reports/figures/recall_curves.png` | Recall against provider and payment shares |
| `reports/posthoc.md` | Optional exploratory RF and workload analysis |
| `data/processed/top_list_2024.csv` | Private eligible-provider list and reasons |
| `data/processed/top_list_2024_shap.parquet` | Private full-precision contributions and baseline |
| `reports/shap_validation.json` | Refitted-score/additivity checks and dependency versions |

The model is refitted deterministically for SHAP; saved scores must match before
explanations are written. Tree-path-dependent TreeSHAP explains raw model log-odds;
its baseline is different from the descriptive medians shown in reason text.
Class-weighted outputs are not calibrated fraud probabilities. Dependency versions can affect exact reproduction.
The original numerical reports are retained where a component has not been rerun;
see [NEXT.md](NEXT.md) for current verification limits.
