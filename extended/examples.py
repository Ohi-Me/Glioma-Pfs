"""Worked examples: recent single-arm phase II trials in recurrent glioblastoma with PFS6 >= 15%, read in three steps:
(1) which assessment items the report states; (2) the selection- and case-mix-corrected expected randomized PFS6 of the drug
(empirical-Bayes case-mix model fitted to all included phase II trials, using every trial of the drug); (3) comparison with the
control a randomized trial would use (bevacizumab-containing 31.4% if the regimen contains bevacizumab, otherwise lomustine 10.9%).
Writes examples.csv, examples.json"""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

lg = lambda p: np.log(p / (1 - p))
ex = lambda x: 1 / (1 + np.exp(-x))
H = json.load(open('winners_curse_results.json'))['hyper_casemix']
mu, bb, bm, tau, sig = H['mu'], H['beta'][0], H['beta'][1], H['tau'], H['sigma']
T = pd.read_csv('../phase23/p23_trials.csv', dtype={'pmid': str})
T['pfs6'] = pd.to_numeric(T['pfs6'], errors='coerce')
T = T[(T['inc'].astype(str) == 'True') & T['pfs6'].notna()].copy()
T['n'] = pd.to_numeric(T['n_enrolled'], errors='coerce')
# Hand-verified (2026-12-05): for these worked examples the extracted n was total enrollment, not the arm or cohort in which
# PFS6 was measured. Use the PFS6 denominator so the Patients column and the shrinkage match the reported PFS6.
PFS6_N = {'34728525': 30,   # selinexor: Arm D (80 mg weekly), PFS6 17.2%; 76 enrolled across Arms A-D
          '34729484': 67,   # marizomib: Parts B + C at <=0.8 mg/m2 with bevacizumab, PFS6 29.8%; 107 across Parts A-C
          '33067319': 27,   # avelumab + axitinib: Cohort-1, PFS6 22.2%; 54 across two cohorts
          '33235994': 19}   # sorafenib + erlotinib: phase II stage 1, 3 of 19 progression-free at 6 months; 35 incl. phase I
T['n'] = [PFS6_N.get(p, n) for p, n in zip(T['pmid'], T['n'])]
T['drug'] = T['investigational'].astype(str).str.strip().str.lower()
T['year'] = pd.to_numeric(T['year'], errors='coerce')
nn = T['n'].fillna(T['n'].median())
p = (T['pfs6'] / 100 * nn + 0.5) / (nn + 1)
T['y'], T['v'] = lg(p), 1 / ((nn + 1) * p * (1 - p))
T['x_bev'] = T['backbone'].astype(str).str.lower().str.contains('bevacizumab').astype(float)
T['x_mixed'] = T['population'].astype(str).str.lower().str.contains('mixed|anaplastic').astype(float)
G = {d: g for d, g in T.groupby('drug')}
st = lambda v: 'yes' if str(v).strip().lower() not in ('', 'nan', 'none', 'not stated') else 'no'
rows = []
sel = T[(T['year'] >= 2020) & (T['pfs6'] >= 15) & (T['x_mixed'] == 0)].sort_values(['year', 'pfs6'], ascending=[False, False])
for _, r in sel.iterrows():
    g = G[r['drug']]
    y = g['y'].to_numpy() - g[['x_bev', 'x_mixed']].to_numpy() @ np.array([bb, bm])
    w = 1 / (g['v'].to_numpy() + sig ** 2)
    prec = 1 / tau ** 2 + w.sum()
    m = (mu / tau ** 2 + (w * y).sum()) / prec + bb * r['x_bev']
    s = np.sqrt(1 / prec)
    ctl = 31.4 if r['x_bev'] == 1 else 10.9
    rows.append(dict(pmid=r['pmid'], year=int(r['year']), drug=r['investigational'], backbone='bevacizumab' if r['x_bev'] == 1 else 'none',
                     n=int(r['n']) if np.isfinite(r['n']) else None, observed_pfs6=float(r['pfs6']),
                     benchmark_used=r.get('historical_benchmark_percent'),
                     interval_stated=st(r.get('mri_interval_weeks')), criteria_stated=st(r.get('response_criteria')),
                     confirmation_stated=st(r.get('confirmation_required')), reader_stated=st(r.get('reader')),
                     phase2_trials_of_drug=int(len(g)), expected_randomized_pfs6=round(float(100 * ex(m)), 1),
                     ci80=[round(float(100 * ex(m - 1.2816 * s)), 1), round(float(100 * ex(m + 1.2816 * s)), 1)],
                     matched_control=ctl, p_above_matched_control=round(float(1 - norm.cdf((lg(ctl / 100) - m) / s)), 2),
                     p_meaningful_gain=round(float(1 - norm.cdf((lg(ctl / 100) + np.log(1.5) - m) / s)), 2), text_source=r['text_source']))
E = pd.DataFrame(rows)
E.to_csv('examples.csv', index=False)
json.dump(dict(trials=len(E), median_observed=float(E['observed_pfs6'].median()) if len(E) else None,
               median_expected=float(E['expected_randomized_pfs6'].median()) if len(E) else None,
               share_all_four_items=float(((E[['interval_stated', 'criteria_stated', 'confirmation_stated', 'reader_stated']] == 'yes').all(axis=1)).mean()) if len(E) else None,
               share_meaningful_gain_likely=float((E['p_meaningful_gain'] >= 0.5).mean()) if len(E) else None),
          open('examples.json', 'w'), indent=1)
print(E.to_string(), flush=True)
print(open('examples.json').read())
