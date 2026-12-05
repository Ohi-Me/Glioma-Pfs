"""Small-study effects and the MU-Glioma-Post segmentation-volume structure check.
Writes extras_results.json"""
import json

import numpy as np
import pandas as pd
from scipy import stats

out = {}
lg = lambda p: np.log(p / (1 - p))


def egger(y, se):
    """Egger regression test: y/se = a + b/se; a != 0 indicates small-study asymmetry."""
    z, prec = y / se, 1 / se
    X = np.c_[np.ones_like(prec), prec]
    beta, res, *_ = np.linalg.lstsq(X, z, rcond=None)
    n = len(z)
    s2 = np.sum((z - X @ beta) ** 2) / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    t = beta[0] / np.sqrt(cov[0, 0])
    return dict(k=int(n), intercept=float(beta[0]), se=float(np.sqrt(cov[0, 0])), p=float(2 * stats.t.sf(abs(t), n - 2)))


# ---------- phase II PFS6 vs trial size ----------
T = pd.read_csv('../phase23/p23_trials.csv')
T['pfs6'] = pd.to_numeric(T['pfs6'], errors='coerce'); T['n'] = pd.to_numeric(T['n_enrolled'], errors='coerce')
T = T[(T['inc'].astype(str) == 'True') & T['pfs6'].notna() & (T['n'] > 0)]
p = (T['pfs6'] / 100 * T['n'] + 0.5) / (T['n'] + 1)
y, se = lg(p).to_numpy(), (1 / np.sqrt((T['n'] + 1) * p * (1 - p))).to_numpy()
rho = stats.spearmanr(T['n'], T['pfs6'])
out['phase2_small_study'] = dict(egger=egger(y, se), spearman_n_vs_pfs6=dict(rho=float(rho.statistic), p=float(rho.pvalue)),
                                 median_pfs6_by_size={'n<30': float(T.loc[T['n'] < 30, 'pfs6'].median()),
                                                      '30-59': float(T.loc[(T['n'] >= 30) & (T['n'] < 60), 'pfs6'].median()),
                                                      '>=60': float(T.loc[T['n'] >= 60, 'pfs6'].median())},
                                 trials_by_size={'n<30': int((T['n'] < 30).sum()), '30-59': int(((T['n'] >= 30) & (T['n'] < 60)).sum()), '>=60': int((T['n'] >= 60).sum())})
T[['pmid', 'n', 'pfs6']].assign(logit=y, se=se).to_csv('funnel_phase2.csv', index=False)

# ---------- control arms ----------
B = pd.read_csv('../phase23/bench2_arms.csv')
B = B[B['duplicate_of_literature'].astype(str) != 'True']
B['n'] = pd.to_numeric(B['n'], errors='coerce'); B['p'] = pd.to_numeric(B['pfs6_any'], errors='coerce')
B = B[B['n'].notna() & B['p'].notna() & (B['n'] > 0)]
pp = (B['p'] / 100 * B['n'] + 0.5) / (B['n'] + 1)
out['control_small_study'] = dict(all=egger(lg(pp).to_numpy(), (1 / np.sqrt((B['n'] + 1) * pp * (1 - pp))).to_numpy()))
for c, g in B.groupby('ctype'):
    if len(g) >= 6:
        q = (g['p'] / 100 * g['n'] + 0.5) / (g['n'] + 1)
        out['control_small_study'][c] = egger(lg(q).to_numpy(), (1 / np.sqrt((g['n'] + 1) * q * (1 - q))).to_numpy())

# ---------- MU-Glioma-Post segmentation volumes: full structure ----------
xl = pd.ExcelFile('../cohort2/raw/MU-Glioma-Post/MU-Glioma-Post_Segmentation_Volumes.xlsx')
inv = {}
for sh in xl.sheet_names:
    d = xl.parse(sh)
    inv[sh] = dict(rows=int(len(d)), columns=[str(c) for c in d.columns],
                   head=d.head(6).astype(str).to_dict('records'),
                   rows_per_patient=d.iloc[:, 0].value_counts().value_counts().sort_index().to_dict())
out['mu_segmentation'] = inv
X = pd.ExcelFile('../cohort2/raw/MU-Glioma-Post/MU-Glioma-Post_ClinicalData-July2025.xlsx')
out['mu_clinical_sheets'] = X.sheet_names
out['mu_clinical_columns'] = [str(c) for c in X.parse(X.sheet_names[-1] if 'MU Glioma Post' not in X.sheet_names else 'MU Glioma Post').columns]
json.dump(out, open('extras_results.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k != 'mu_segmentation'}, indent=1, default=str)[:4000], flush=True)
print('DONE', flush=True)
