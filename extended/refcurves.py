"""Item 7 (adapted): contemporary reference PFS curves for control arms.
Each control arm with both PFS6 and median PFS gives a Weibull curve S(t) = exp(-(t/lam)^k) through S(6) = PFS6 and S(median) = 0.5.
log(lam) and log(k) are pooled by control type with random effects; the pooled curve and an 80% prediction band (between-arm spread)
give landmark PFS at 3, 6, 9 and 12 months. External check: the digitised bevacizumab control curve of the GLOBE trial (not an input).
Writes refcurves_results.json, refcurves_landmarks.csv, refcurves_curves.csv"""
import json

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
B = pd.read_csv('../phase23/bench2_arms.csv')
B = B[B['duplicate_of_literature'].astype(str) != 'True'].copy()
for c in ('n', 'pfs6_rep', 'median'):
    B[c] = pd.to_numeric(B[c], errors='coerce')
D = B[B['pfs6_rep'].between(1, 95) & (B['median'] > 0)].copy()
p6 = D['pfs6_rep'] / 100
m = D['median']
ok = ((m < 6) & (p6 < 0.5)) | ((m > 6) & (p6 > 0.5))   # consistent pairs only (median and PFS6 on the same side of 50%)
D = D[ok].copy()
p6, m = D['pfs6_rep'] / 100, D['median']
D['k'] = np.log(np.log(1 / p6) / np.log(2)) / np.log(6 / m)
D['lam'] = m / np.log(2) ** (1 / D['k'])
D = D[(D['k'] > 0.2) & (D['k'] < 6)]
out = dict(arms_with_both=int(len(D)), by_type=D['ctype'].value_counts().to_dict())


def pool(x, w):
    """DerSimonian-Laird with approximate within-arm variance 1/w."""
    v = 1 / w
    ww = 1 / v
    mu = np.sum(ww * x) / ww.sum()
    q = np.sum(ww * (x - mu) ** 2)
    c = ww.sum() - np.sum(ww ** 2) / ww.sum()
    t2 = max(0.0, (q - (len(x) - 1)) / c) if len(x) > 1 else 0.0
    wr = 1 / (v + t2)
    mu = np.sum(wr * x) / wr.sum()
    return mu, np.sqrt(1 / wr.sum()), np.sqrt(t2)


S = lambda t, lam, k: np.exp(-(t / lam) ** k)
t_grid = np.round(np.arange(0, 24.01, 0.25), 2)
rows, curves, res = [], [], {}
for name, g in list(D.groupby('ctype')) + [('all', D), ('glioblastoma-only, lomustine', D[(D['ctype'] == 'lomustine') & (D['gbm_only'].astype(str) == 'True')])]:
    if len(g) < 3:
        continue
    w = g['n'].fillna(g['n'].median()).fillna(50).to_numpy() / 4  # approximate precision of log parameters ~ n/4
    ml, sl, tl = pool(np.log(g['lam'].to_numpy()), w)
    mk, sk, tk = pool(np.log(g['k'].to_numpy()), w)
    lam_s = np.exp(rng.normal(ml, np.sqrt(sl ** 2 + tl ** 2), 4000)); k_s = np.exp(rng.normal(mk, np.sqrt(sk ** 2 + tk ** 2), 4000))
    lam0, k0 = np.exp(ml), np.exp(mk)
    land = {}
    for t in (3, 6, 9, 12):
        s = S(t, lam_s, k_s)
        land[t] = dict(pooled=round(100 * float(S(t, lam0, k0)), 1), pi80=[round(100 * float(np.percentile(s, 10)), 1), round(100 * float(np.percentile(s, 90)), 1)])
        rows.append(dict(control=name, arms=len(g), month=t, pfs_pooled=land[t]['pooled'], pi80_lo=land[t]['pi80'][0], pi80_hi=land[t]['pi80'][1]))
    med = lam0 * np.log(2) ** (1 / k0)
    res[name] = dict(arms=int(len(g)), lam=float(lam0), k=float(k0), median_months=round(float(med), 2), landmarks=land)
    for t in t_grid:
        s = S(t, lam_s, k_s)
        curves.append(dict(control=name, month=t, pfs=float(S(t, lam0, k0)), lo80=float(np.percentile(s, 10)), hi80=float(np.percentile(s, 90))))
out['reference'] = res

# external check against the digitised GLOBE bevacizumab control curve (grid in days)
try:
    C = pd.read_csv('../real_curves/curves2.csv').set_index('id')
    if 'GLOBE_Bev' in C.index and 'bevacizumab' in res:
        days = np.array([float(c) for c in C.columns]); surv = C.loc['GLOBE_Bev'].to_numpy(float)
        mo = days / 30.44
        chk = {}
        for t in (3, 6, 9, 12):
            j = np.argmin(np.abs(mo - t))
            r = res['bevacizumab']
            s_ref = S(t, r['lam'], r['k'])
            chk[t] = dict(globe_digitised=round(100 * float(surv[j]), 1), reference=round(100 * float(s_ref), 1),
                          inside_pi80=bool(r['landmarks'][t]['pi80'][0] <= 100 * surv[j] <= r['landmarks'][t]['pi80'][1]))
        out['external_check_GLOBE_bevacizumab'] = chk
except Exception as e:  # noqa: BLE001
    out['external_check_GLOBE_bevacizumab'] = f'not done: {e}'
pd.DataFrame(rows).to_csv('refcurves_landmarks.csv', index=False)
pd.DataFrame(curves).to_csv('refcurves_curves.csv', index=False)
json.dump(out, open('refcurves_results.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float), flush=True)
