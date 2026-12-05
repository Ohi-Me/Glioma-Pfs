"""Contemporary control-arm PFS6 benchmark from the literature arms (arms_controls.csv) plus control arms
posted on ClinicalTrials.gov (ctgov_arms.csv) that are not already in the literature set (same n within 5 and same PFS6 within
2 points or median within 0.3 months = duplicate). Random effects (DerSimonian-Laird, Hartung-Knapp CI) on logit PFS6.
Reported PFS6 only, and reported or derived from median PFS (exponential 0.5^(6/median)). Writes bench2_results.json, bench2_arms.csv."""
import json
import re

import numpy as np
import pandas as pd
from scipy import stats


def dl(p, n):
    p = np.clip(np.asarray(p, float) / 100, .005, .995)
    n = np.asarray(n, float)
    y, v = np.log(p / (1 - p)), 1 / (n * p * (1 - p))
    k = len(y)
    if k < 3:
        return dict(k=k)
    w = 1 / v
    mu_f = np.sum(w * y) / w.sum()
    Q = np.sum(w * (y - mu_f) ** 2)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (v + tau2)
    mu = np.sum(ws * y) / ws.sum()
    se = np.sqrt(max(np.sum(ws * (y - mu) ** 2) / (k - 1), 1e-12) / ws.sum())
    t = stats.t.ppf(.975, k - 1)
    ex = lambda x: round(float(100 / (1 + np.exp(-x))), 1)
    return dict(k=k, patients=int(n.sum()), pooled_pfs6=ex(mu), ci95=[ex(mu - t * se), ex(mu + t * se)],
                pi95=[ex(mu - t * np.sqrt(tau2 + se ** 2)), ex(mu + t * np.sqrt(tau2 + se ** 2))], I2=round(float(max(0, (Q - (k - 1)) / Q)) if Q > 0 else 0, 2),
                pct_arms_ge15=round(100 * float((100 * p >= 15).mean()), 1))


ctype = lambda s: ('lomustine' if re.search('lomustine|ccnu', s) and 'bevacizumab' not in s else 'bevacizumab' if 'bevacizumab' in s and not re.search('lomustine|ccnu', s)
                   else 'lomustine+bevacizumab' if 'bevacizumab' in s else 'other')
L = pd.read_csv('arms_controls.csv', dtype={'pmid': str})
L = pd.DataFrame(dict(source='literature', id=L.pmid, n=L.n, pfs6_rep=L.pfs6_rep, median=L.median_pfs, pfs6_any=L.pfs6_any, ctype=L.ctype, gbm_only=L.tumour.eq('glioblastoma')))
C = pd.read_csv('ctgov_arms.csv')
C = C[C.recurrent & C.control]
rows = []
for (nct, g), d in C.groupby(['nct', 'group']):
    rep = d[d.kind == 'pfs6'].pfs6_percent.dropna()
    med = d[d.kind == 'median'].median_pfs_months.dropna()
    n = pd.to_numeric(d.n, errors='coerce').dropna()
    m = float(med.iloc[0]) if len(med) else np.nan
    r = float(rep.iloc[0]) if len(rep) else np.nan
    rows.append(dict(source='ctgov', id=nct, n=float(n.max()) if len(n) else np.nan, pfs6_rep=r, median=m,
                     pfs6_any=r if np.isfinite(r) else (100 * 0.5 ** (6 / m) if m > 0 else np.nan), ctype=ctype(str(d.interventions.iloc[0]).lower() + ' ' + g.lower()),
                     gbm_only=bool(d.gbm_only.astype(str).str.lower().eq('true').any()) if 'gbm_only' in d else np.nan))
CG = pd.DataFrame(rows)
# Hand-verified corrections against the registry record (ClinicalTrials.gov NCT04406272). The control type above is read from the
# trial's intervention list, which is shared by all its groups. In this trial Group B received VB-111 after surgery (not a control),
# and Group C ("placebo before surgery; standard of care after surgery") is the control, but its standard of care is not named and
# bevacizumab is listed only for Groups A and B (supportive care at progression), so it is classed as 'other'.
VERIFIED_DROP = {('NCT04406272', 'Group B: Placebo Before Surgery; VB-111 After Surgery')}
VERIFIED_CTYPE = {('NCT04406272', 'Group C: Placebo Before Surgery; Standard of Care After Surgery'): 'other'}
if len(CG):
    CG['_g'] = [g for (_, g), _ in C.groupby(['nct', 'group'])]
    CG = CG[[(i, g) not in VERIFIED_DROP for i, g in zip(CG.id, CG._g)]].copy()
    CG['ctype'] = [VERIFIED_CTYPE.get((i, g), t) for i, g, t in zip(CG.id, CG._g, CG.ctype)]
    assert not any(i == 'NCT04406272' and t == 'bevacizumab' for i, t in zip(CG.id, CG.ctype))
    CG = CG.rename(columns={'_g': 'group'})
dup = []
for _, c in CG.iterrows():
    same = L[(abs(L.n - c.n) <= 5) & ((abs(L.pfs6_any - c.pfs6_any) <= 2) | (abs(L['median'] - c['median']) <= 0.3))]
    dup.append(len(same) > 0)
CG['duplicate_of_literature'] = dup
A = pd.concat([L.assign(duplicate_of_literature=False), CG], ignore_index=True)
A.to_csv('bench2_arms.csv', index=False)
U = A[~A.duplicate_of_literature]
out = dict(note='PROVISIONAL', ctgov_control_arms=len(CG), ctgov_duplicates=int(CG.duplicate_of_literature.sum()) if len(CG) else 0)
for lab, col in (('reported', 'pfs6_rep'), ('reported_or_derived', 'pfs6_any')):
    r = {}
    for name, d in (('literature', U[U.source == 'literature']), ('ctgov_new', U[U.source == 'ctgov']), ('combined', U)):
        d = d.dropna(subset=[col, 'n'])
        d = d[d.n > 0]
        r[name] = dl(d[col], d.n)
        for ct, g in d.groupby('ctype'):
            r[f'{name}_type={ct}'] = dl(g[col], g.n)
    out[lab] = r
json.dump(out, open('bench2_results.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
