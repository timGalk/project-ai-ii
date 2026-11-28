# E4 Leakage checklist (prep; run after E2 labels exist)

Status: **draft, 26 Nov 2026**. Each item gets a PASS / FAIL / N/A, with evidence, in `reports/leakage.md` once `src/eval/labels.py` (E2) produces labels and splits. Run it **before** any model or baseline is scored on the test split. If any item FAILs, stop: do not report test metrics until it is fixed.

## 0. Assumed schema (ASSUMPTION until E2 exists; rename to match)

| Frame | One row per | Columns used below |
|---|---|---|
| `labels` | positive provider (matched LEIE exclusion event) | `npi` (str), `excl_date` (datetime), `rein_date` (datetime / NaT), `excl_type` (str), `match_method` (`"npi"` / `"name_state"` / ...), `leie_last`, `leie_first`, `leie_state`, `source_file` |
| `feat` | (npi, feature_year) used for modelling | `npi` (str), `feature_year` (int), feature columns `X_COLS` |
| `split` | (npi, feature_year) | `npi`, `feature_year`, `split` (`"train"`/`"valid"`/`"test"`), `label_start`, `label_end` (datetimes; inclusive label window for that row, starting on 1 Jan of `feature_year + 1`), `y` (0/1, set by E2: 1 if the provider's exclusion falls inside this row's window) |
| `cms` | raw CMS by-provider rows loaded, all years | `Rndrng_NPI`, `year`, `Rndrng_Prvdr_State_Abrvtn`, `Rndrng_Prvdr_Last_Org_Name`, `Rndrng_Prvdr_First_Name` |
| `nppes` | NPI from the NPPES file used | `npi`, `snapshot_date` |
| `cfg` | frozen eval config (`eval_config.json`) | `K`, `fraud_excl_types`, `feature_years`, `label_window_years` |

Helper frames: `m = split.merge(labels, on="npi", how="left")`, `tr = m[m.split == "train"]`, `te = m[m.split == "test"]`, `pos = m[m.y == 1]` (in-window positive rows), `ever = m[m.excl_date.notna()]` (every row of any NPI that ever matched LEIE).

A label belongs to a **provider-year row**, not to a provider. A provider excluded in 2025 has a 2024 row with `y = 1` (window 2025) and possibly a 2023 row with `y = 0`. That is why A2, D1, D2 and C1 use `pos` and A1 uses `ever`.

**LEIE parsing gotcha (apply in E2 before any check):** `EXCLDATE`, `REINDATE` and `WAIVERDATE` are integers in `YYYYMMDD` form, and **`0` means "none"**. `NPI` is also `0` when unknown (only ~10.6% of LEIE rows have a usable NPI in the pilot). Parse like this:

```python
d = lambda s: pd.to_datetime(s.astype("Int64").astype("string").replace("0", pd.NA), format="%Y%m%d")
leie["excl_date"], leie["rein_date"] = d(leie.EXCLDATE), d(leie.REINDATE)
assert leie.excl_date.notna().all()                    # every exclusion has a date
assert (leie.excl_date.dt.year.between(1977, 2026)).all()
```

Verified on `data/leie_snapshot.csv`: every row parses, the dates run from 1977-07-01 to 2026-10-20, and **0 rows have a REINDATE**. That confirms the current snapshot carries no reinstatement information (see C1).

If 0 is not mapped to NaT, a date of 0 either crashes `to_datetime` or silently becomes 1970. A 1970 date makes every "feature year < exclusion" check below pass when it should fail.

---

## A. Temporal leakage

### A1. Feature year is strictly before the exclusion date
**Why:** CMS by-provider files cover a full **calendar year**. A provider excluded mid-year Y still appears in the year-Y file, and that file can include billing both before and after the exclusion date. Year-Y features are therefore *not* "before exclusion". The rule is `feature_year < excl_date.year`, not `<=`.
**Test:**
```python
after_excl = ever[(ever.feature_year >= ever.excl_date.dt.year) & ~(ever.rein_date.dt.year < ever.feature_year)]
assert after_excl.empty, after_excl[["npi", "feature_year", "excl_date"]]
```
This runs on `ever`, not `pos`. Any row whose feature year is at or after the exclusion year, for a provider who was not reinstated before that year, is a real FAIL. One of three things is wrong: (a) the provider billed after exclusion, so the features are post-event; (b) an already-caught provider was kept as a **negative** (`y = 0`), which is label noise; or (c) the entity match is wrong. Drop these rows in E2, and list (c) cases for C2.

### A2. The label event falls inside the declared label window
**Why:** a positive is "excluded within W years after the feature year". Events outside the window are either leakage (before it) or a different task (after it).
**Test:**
```python
assert pos.excl_date.between(pos.label_start, pos.label_end).all()
assert (m.y == m.excl_date.between(m.label_start, m.label_end)).all()   # y is exactly "event in window" (NaT -> 0)
assert (pos.label_start > pd.to_datetime(pos.feature_year.astype(str) + "-12-31")).all()
```

### A3. No post-exclusion (or future-year) billing is used in features
**Why:** excluded providers stop billing, so "disappears next year", `n_years_present` or "growth to next year" features encode the label itself.
**Test:** every CMS row feeding a feature row must come from the feature year or earlier, and never from the exclusion year or later:
```python
used = feat_sources  # (npi, feature_year, source_year) recorded by the feature builder
assert (used.source_year <= used.feature_year).all()
u = used.merge(labels, on="npi"); assert not (u.source_year >= u.excl_date.dt.year).any()
assert not [c for c in X_COLS if re.search(r"next|future|later|n_years|last_year_billed|dropout|growth_fwd", c, re.I)]
```
If the feature builder does not record `source_year`, that is a FAIL in itself: add it.

### A4. Split by time, not at random
**Why:** a random split puts the same exclusion era, and often the same provider, on both sides, which inflates metrics. The primary evaluation is out-of-time. A random split may be reported only as a secondary result, clearly labelled.
**Test:**
```python
assert tr.feature_year.max() < te.feature_year.min()
assert tr.label_end.max() <= te.label_start.min()   # label windows do not overlap
```

### A5. NPPES snapshot date is not after the feature cutoff
**Why:** NPPES deactivation date/reason, updated addresses and taxonomy changes often *follow* an exclusion or death. A 2026 NPPES file joined onto 2021 features leaks the future.
**Test:**
```python
assert nppes.snapshot_date.max() <= pd.Timestamp(f"{cfg['feature_years'][-1]}-12-31")  # or: only static fields
assert not [c for c in X_COLS if re.search(r"deactiv|reactiv|last_update|nppes_status", c, re.I)]
```
If only a current NPPES file is available, use only fields that do not change (entity type, enumeration date) and write that down.

---

## B. Label-derived and fitting leakage

### B1. No LEIE-derived features
**Why:** the LEIE `SPECIALTY`, `GENERAL`, `EXCLTYPE` and address fields, or a "has an LEIE match" flag, are the label in disguise.
**Test:**
```python
assert not [c for c in X_COLS if re.search(r"leie|excl|rein|waiver|sanction|oig|upin|general", c, re.I)]
assert set(X_COLS).isdisjoint(set(leie.columns) | {"excl_date", "rein_date", "excl_type", "match_method"})
```
**Sanity test:** shuffle the train labels and retrain. Precision@K on test must drop to about the base rate. If it does not, something other than the features is carrying label information.

### B2. Preprocessing is fit on train only
**Why:** imputer medians, scalers, log/clip thresholds, PCA, *peer-group medians/MADs used as model features*, and target encoders fitted on all rows leak the test distribution, and with target encoding they leak test labels.
**Test (perturbation):** fit the pipeline on train. Then multiply the test features by 1000 and fit again. The fitted parameters and the train predictions must be identical:
```python
p1 = fit(train, test); p2 = fit(train, test.assign(**{c: test[c] * 1000 for c in X_COLS}))
np.testing.assert_allclose(p1.predict(train[X_COLS]), p2.predict(train[X_COLS]))
```
Also, no target or label encoding may use test labels: `assert "target" not in str(pipeline).lower()`, or check it by hand.
**Note on E3 baselines:** `peer_zscore_baseline` computes medians/MADs over whatever frame it is given. That frame is same-year *features only*, with no labels, so scoring the test year against its own peers is not label leakage. If the model's peer features are fitted on train years instead, document that difference.

### B3. K, metrics and label definition are fixed before any test result
**Why:** choosing K, the exclusion-type set or the label window after seeing test numbers is selection on the test set.
**Test:** `eval_config.json` (holding `K`, `fraud_excl_types`, `label_window_years`) is committed **before** the first test-metric report:
```bash
test "$(git log -1 --format=%ct -- eval_config.json)" -lt "$(git log --diff-filter=A --format=%ct -- reports/evaluation.md | tail -1)"
```
```python
assert cfg["K"] == [100, 500, 1000, "1%"]   # values as frozen; any change needs a new dated config and a note
```
The test split is scored once. Model selection uses `valid` only.

---

## C. Label quality (weak labels)

### C1. Reinstatement / survivorship bias
**Why:** the *current* LEIE drops providers who have been reinstated. Labels for older windows built from today's snapshot therefore miss short exclusions. They under-count positives and skew toward severe, long-lasting cases, so older test windows look different from newer ones.
**Test:** labels for historical windows must come from dated monthly exclusion and reinstatement supplements, or from a historical snapshot, not only from today's file:
```python
assert labels.source_file.str.contains(r"supplement|\d{4}-\d{2}|UPDATED_\d", regex=True).all()
assert labels.rein_date.notna().sum() > 0          # zero reinstated positives => built from current LEIE only
print(m.groupby("split").y.mean())   # base rate per split; a big drift needs a note
```
**Also:** the positive is the *exclusion event* in the window. It must not depend on "still excluded today": `assert not labels.columns.str.contains("currently_excluded").any()`.

### C2. Entity-match errors create fake positives
**Why:** LEIE uses `NPI == 0` as a placeholder, and many rows lack an NPI. Name+state matching can attach an exclusion to the wrong person (common surnames, organisations with similar names). A false positive in the top-K looks like model skill.
**Tests:**
```python
assert labels.npi.str.fullmatch(r"[12]\d{9}").all()        # no "0", no blanks, valid NPI shape
assert not labels.npi.duplicated().any()                     # one event per NPI (keep the earliest exclusion in the window)
luhn = lambda n: sum(sum(divmod(2 * int(c), 10)) if i % 2 else int(c) for i, c in enumerate(("80840" + n)[::-1])) % 10 == 0
assert labels.npi.map(luhn).all()                            # NPI check digit (prefix 80840); verified: 12,616/12,616 pilot CMS NPIs pass
chk = labels.merge(cms.drop_duplicates("Rndrng_NPI"), left_on="npi", right_on="Rndrng_NPI")
assert (chk.leie_state == chk.Rndrng_Prvdr_State_Abrvtn).mean() >= 0.90   # state agreement; investigate misses
assert (chk.leie_last.str.upper() == chk.Rndrng_Prvdr_Last_Org_Name.str.upper()).mean() >= 0.90
```
**E2 dependency:** the pilot loader (`download_data.py` `COLUMNS`) does **not** fetch `Rndrng_Prvdr_Last_Org_Name` or `Rndrng_Prvdr_First_Name`. These are standard columns of the CMS by-provider file, and the name checks need them added to the download.

Hand-check 30 random positives (name, state, specialty). Report metrics with **NPI-exact matches only** as the primary result, and with name-based matches added as a sensitivity check (`match_method`).

### C3. Only fraud-relevant exclusion types are positives
**Why:** some exclusion types (e.g. licence revocation, default on a student loan) are not billing fraud. R4 decides the set.
**Test:**
```python
assert labels.excl_type.isin(cfg["fraud_excl_types"]).all()
```

---

## D. Split integrity

### D1. Duplicate NPIs within and across splits
**Why:** an out-of-time design legitimately has the same NPI in train (year T) and test (year T+1). What must not happen is the *same exclusion event* counted as a positive in both splits, or a train-positive NPI scored again in test, where the model has memorised it.
**Tests:**
```python
assert not split.duplicated(["npi", "feature_year"]).any()             # one row per provider-year
assert not split.groupby("feature_year").npi.apply(lambda s: s.duplicated().any()).any()
tr_pos, te_pos = set(tr.loc[tr.y == 1, "npi"]), set(te.loc[te.y == 1, "npi"])
assert not tr_pos & te_pos                                              # no event counted twice
assert not set(te.npi) & tr_pos     # policy: drop train positives from test (or justify keeping them)
```
For any secondary **random** split, group by NPI: `assert not set(tr.npi) & set(te.npi)`.

### D2. Enough positives per split before K is locked
**Why:** the pilot matched 0 of 12,616 dermatologists. With a handful of positives, Recall@K is noise.
**Test:**
```python
print(m.groupby("split").y.sum())
assert m.groupby("split").y.sum().min() >= 20   # threshold to agree with the team; below it, report counts and confidence intervals only
```

---

## E. "Expensive = risky" trap (PLAN §8; not leakage, but checked in the same gate)

- Report the Spearman correlation between the model score and `total_payment_baseline`. If it is above about 0.8, the model is mostly ranking by volume: `print(model_score.corr(total_payment_baseline(df), method="spearman"))`.
- Report the share of the top-K in each volume quartile. In the pilot, 75% of top-2% flags were bottom-quartile, which is a small-practice skew.
- The model must beat **both** `total_payment_baseline` and `peer_zscore_baseline` (per specialty) on Precision@K and Lift@K. Beating `random_baseline` alone is not enough.

## Open TODOs
- TODO: confirm the real column names once E2 (`labels.py`) and the feature builder exist, and turn sections A to D into `tests/test_leakage.py` running on the real artifacts.
- TODO: agree the minimum positives per split (D2) and the train-positive-in-test policy (D1) with Timur.
- TODO: confirm with Jakub whether the dated LEIE supplements are downloaded (C1) and which NPPES snapshot date is used (A5).
