"""Robustness analyses.
A. Full-Bayes version of the case-mix winner's-curse model (random-walk Metropolis on mu, beta_bev, beta_mixed, log tau, log sigma,
   marginal likelihood): does propagating hyperparameter uncertainty change predictions and interval coverage?
B. Corrected go rule, backtest on the observed drugs: which drugs with PFS6 >= 15% would still be 'go' if the decision used the
   expected randomised PFS6 (case-mix model) against the control their backbone implies; how many of the drugs that later failed
   in randomised trials in recurrent disease would have been stopped.
C. LUMIERE second automated reader: list the figshare collection and download a feature table of the second segmentation tool
   (HD-GLIO-AUTO) if one is published as a separate table.
Writes strengthen_results.json, corrected_rule_backtest.csv"""
import json

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

rng = np.random.default_rng(11)
P23 = '../phase23/'
out = {}
lg = lambda p: np.log(p / (1 - p))
ex = lambda x: 1 / (1 + np.exp(-x))


def logit_obs(pct, n):
    n = np.where(np.isfinite(n) & (n > 0), n, np.nanmedian(n))
    p = (pct / 100 * n + 0.5) / (n + 1)
    return lg(p), 1 / ((n + 1) * p * (1 - p))


T = pd.read_csv(P23 + 'p23_trials.csv')
T['pfs6'] = pd.to_numeric(T['pfs6'], errors='coerce')
T = T[(T['inc'].astype(str) == 'True') & np.isfinite(T['pfs6'])].copy()
T['n'] = pd.to_numeric(T['n_enrolled'], errors='coerce')
T['drug'] = T['investigational'].astype(str).str.strip().str.lower()
T['y'], T['v'] = logit_obs(T['pfs6'].to_numpy(float), T['n'].to_numpy(float))
T['x_bev'] = T['backbone'].astype(str).str.lower().str.contains('bevacizumab').astype(float)
T['x_mixed'] = T['population'].astype(str).str.lower().str.contains('mixed|anaplastic').astype(float)
groups = [(g['y'].to_numpy(), g['v'].to_numpy(), g[['x_bev', 'x_mixed']].to_numpy()) for _, g in T.groupby('drug')]


def loglik(p):
    mu, b1, b2, lt, ls = p
    t2, s2 = np.exp(2 * lt), np.exp(2 * ls)
    b = np.array([b1, b2])
    tot = 0.0
    for y, v, X in groups:
        r = y - mu - X @ b
        C = np.diag(v + s2) + t2
        _, ld = np.linalg.slogdet(C)
        tot -= 0.5 * (ld + r @ np.linalg.solve(C, r))
    return tot


def logprior(p):
    mu, b1, b2, lt, ls = p
    return (norm.logpdf(mu, -1.5, 2) + norm.logpdf(b1, 0, 1) + norm.logpdf(b2, 0, 1)
            + norm.logpdf(np.exp(lt), 0, 1) + lt + norm.logpdf(np.exp(ls), 0, 1) + ls)


H = json.load(open('winners_curse_results.json'))['hyper_casemix']
cur = np.array([H['mu'], H['beta'][0], H['beta'][1], np.log(H['tau']), np.log(H['sigma'])])
lp = loglik(cur) + logprior(cur)
step = np.array([0.08, 0.12, 0.12, 0.25, 0.08])
draws, acc = [], 0
for it in range(24000):
    prop = cur + step * rng.normal(size=5)
    lpp = loglik(prop) + logprior(prop)
    if np.log(rng.random()) < lpp - lp:
        cur, lp = prop, lpp
        acc += 1
    if it >= 4000 and it % 10 == 0:
        draws.append(cur.copy())
D = np.array(draws)
q = lambda a: [round(float(x), 3) for x in np.percentile(a, [2.5, 50, 97.5])]
out['full_bayes'] = dict(acceptance=round(acc / 24000, 3), draws=len(D), mu=q(D[:, 0]), beta_bev=q(D[:, 1]), beta_mixed=q(D[:, 2]),
                         tau=q(np.exp(D[:, 3])), sigma=q(np.exp(D[:, 4])),
                         drug_share_of_variance=q(np.exp(2 * D[:, 3]) / (np.exp(2 * D[:, 3]) + np.exp(2 * D[:, 4]))))
print('full bayes', out['full_bayes'], flush=True)

A = pd.read_csv(P23 + 'arms_pairs.csv')
A['drug'] = A['agent'].astype(str).str.strip().str.lower()
R = A.drop_duplicates(['drug', 'r_pmid', 'r_label']).copy()
R = R[R['drug'].isin(set(T['drug']))].reset_index(drop=True)
R['r_n'] = pd.to_numeric(R['r_n'], errors='coerce')
R['ry'], R['rv'] = logit_obs(pd.to_numeric(R['r_pfs6']).to_numpy(float), R['r_n'].to_numpy(float))
R['x_bev'] = R['r_label'].astype(str).str.lower().str.contains('bevacizumab').astype(float)
G = {d: g for d, g in T.groupby('drug')}
sub = D[rng.choice(len(D), 600, replace=False)]
res = []
for i, r in R.iterrows():
    g = G[r['drug']]
    sims = []
    for mu, b1, b2, lt, ls in sub:
        y = g['y'].to_numpy() - g[['x_bev', 'x_mixed']].to_numpy() @ np.array([b1, b2])
        w = 1 / (g['v'].to_numpy() + np.exp(2 * ls)); prec = 1 / np.exp(2 * lt) + w.sum()
        m = (mu / np.exp(2 * lt) + (w * y).sum()) / prec + b1 * r['x_bev']
        sims.append(rng.normal(m, np.sqrt(1 / prec + r['rv']), 20))
    s = np.concatenate(sims)
    lo, hi = np.percentile(s, [10, 90])
    res.append(dict(drug=r['drug'], obs=float(r['r_pfs6']), pred=float(100 * ex(np.median(s))), cover80=bool(lo <= r['ry'] <= hi),
                    width80=float(100 * (ex(hi) - ex(lo)))))
F = pd.DataFrame(res)
out['full_bayes_prediction'] = dict(arms=len(F), rmse=round(float(np.sqrt(np.mean((F['pred'] - F['obs']) ** 2))), 2),
                                    cover80=round(float(F['cover80'].mean()), 3), mean_width80_points=round(float(F['width80'].mean()), 1),
                                    note='hyperparameters from phase II trials only; randomised outcomes are not used in fitting')
print('fb prediction', out['full_bayes_prediction'], flush=True)

# ---------- B. corrected go rule, backtest ----------
L = pd.read_csv(P23 + 'linkage_table.csv')
failed_rec = set(L[L['setting'].astype(str).str.lower() == 'recurrent']['drug'].astype(str).str.lower())
mu, b1, b2 = H['mu'], H['beta'][0], H['beta'][1]
tau, sig = H['tau'], H['sigma']
rows = []
for d, g in G.items():
    if g['pfs6'].max() < 15:
        continue
    bev = float(g['x_bev'].mean() >= 0.5)
    y = g['y'].to_numpy() - g[['x_bev', 'x_mixed']].to_numpy() @ np.array([b1, b2])
    w = 1 / (g['v'].to_numpy() + sig ** 2); prec = 1 / tau ** 2 + w.sum()
    m = (mu / tau ** 2 + (w * y).sum()) / prec + b1 * bev
    s = np.sqrt(1 / prec)
    ctl = 0.314 if bev else 0.109
    target = lg(ctl) + np.log(1.5)
    p_beat = float(1 - norm.cdf((target - m) / s))
    rows.append(dict(drug=d, phase2_trials=len(g), best_phase2_pfs6=float(g['pfs6'].max()), bevacizumab_backbone=bool(bev),
                     expected_randomised_pfs6=round(float(100 * ex(m)), 1), control_pfs6=100 * ctl, p_meaningful_gain=round(p_beat, 3),
                     corrected_go=p_beat >= 0.5, tested_and_failed_in_recurrent_rct=d in failed_rec))
B = pd.DataFrame(rows).sort_values('p_meaningful_gain', ascending=False)
B.to_csv('corrected_rule_backtest.csv', index=False)
ff = B[B['tested_and_failed_in_recurrent_rct']]
out['corrected_rule'] = dict(go15_drugs=int(len(B)), corrected_go=int(B['corrected_go'].sum()),
                             failed_in_recurrent_rct=int(len(ff)), failed_stopped_by_corrected_rule=int((~ff['corrected_go']).sum()),
                             failed_drugs=ff[['drug', 'best_phase2_pfs6', 'expected_randomised_pfs6', 'control_pfs6', 'p_meaningful_gain']].to_dict('records'),
                             rule='go if P(expected randomised PFS6 beats the backbone-matched control by OR 1.5) >= 0.5')
print('rule', {k: v for k, v in out['corrected_rule'].items() if k != 'failed_drugs'}, flush=True)

# ---------- C. LUMIERE figshare listing ----------
try:
    arts = requests.get('https://api.figshare.com/v2/collections/5904905/articles', params=dict(page_size=100), timeout=30).json()
    files = []
    for a in arts:
        fl = requests.get(f"https://api.figshare.com/v2/articles/{a['id']}/files", timeout=30).json()
        files += [dict(article=a.get('title'), name=f['name'], size_mb=round(f['size'] / 1e6, 1), url=f['download_url']) for f in fl]
    out['lumiere_files'] = [{k: v for k, v in f.items() if k != 'url'} for f in files]
    for f in files:
        nm = f['name'].lower()
        if nm.endswith('.csv') and ('hd-glio' in nm or 'hdglio' in nm) and f['size_mb'] < 300:
            r = requests.get(f['url'], timeout=300)
            open('../lumiere/data/' + f['name'], 'wb').write(r.content)
            out.setdefault('downloaded', []).append(f['name'])
except Exception as e:  # noqa: BLE001
    out['lumiere_files'] = f'listing failed: {e}'
json.dump(out, open('strengthen_results.json', 'w'), indent=1, default=str)
print(json.dumps(out.get('lumiere_files'), default=str)[:3000], out.get('downloaded'), flush=True)
print('DONE', flush=True)
