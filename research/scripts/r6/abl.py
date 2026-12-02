# ruff: noqa
# Archived scratch script from the R6 methods work (26 Nov 2026); reproduces the pilot ablation in research/evaluation_methods.md.
# Usage: python abl.py <pilot_root>. NOT runnable from this repo alone: needs the pilot's experiment.py,
# data/providers_2024.csv and results/comparison.json under <pilot_root> (not committed).
import json, sys
import numpy as np, pandas as pd
root = sys.argv[1]
sys.path.insert(0, root)
import experiment as ex
fr, _ = ex.validate_profiles(pd.read_csv(f"{root}/data/providers_2024.csv", dtype=str))
X = ex.feature_matrix(fr)
cmp = json.load(open(f"{root}/results/comparison.json"))
npi = fr["Rndrng_NPI"].to_numpy()
tr = np.isin(npi, cmp["split"]["train_npis"]); te = ~tr
vol = pd.to_numeric(fr["Tot_Benes"], errors="coerce").to_numpy()
q25 = np.nanpercentile(vol[tr], 25); print("q25", q25, "train", tr.sum(), "test", te.sum())
pay = pd.to_numeric(fr["Tot_Mdcr_Pymt_Amt"], errors="coerce").to_numpy()
med = np.nanmedian(X[tr], 0); Xi = np.where(np.isnan(X), med, X)
c = np.median(Xi[tr], 0); s = np.median(np.abs(Xi[tr] - c), 0); s[s == 0] = 1
Z = (Xi - c) / s
names = ex.FEATURES
def report(label, score, mask=te):
    idx = np.where(mask)[0]; k = int(np.ceil(0.02 * te.sum()))
    top = idx[np.argsort(-score[idx], kind="stable")[:k]]
    rho = pd.Series(score[idx]).corr(pd.Series(pay[idx]), method="spearman")
    print(f"{label:55s} k={k} small(<=Q1)={np.mean(vol[top] <= q25):.2f} spearman_vs_pay={rho:+.2f}")
allc = list(range(7)); novol = [i for i, n in enumerate(names) if n not in ("log_beneficiaries", "log_hcpcs")]
report("pilot replica: two-sided, all 7", np.abs(Z[:, allc]).mean(1))
report("two-sided, drop volume (5 feats)", np.abs(Z[:, novol]).mean(1))
report("upper-tail, drop volume", np.clip(Z[:, novol], 0, None).mean(1))
report("upper-tail, drop volume, floor benes>=Q1 (train Q1)", np.clip(Z[:, novol], 0, None).mean(1), te & (vol > q25))
report("upper-tail, drop volume & bene_risk", np.clip(Z[:, [i for i in novol if names[i] != 'beneficiary_risk']], 0, None).mean(1))
report("total payment baseline", pay)
