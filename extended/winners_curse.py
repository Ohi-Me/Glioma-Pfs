"""Winner's-curse (selection) correction for phase II PFS6, validated leave-one-drug-out on later randomised arms.
Empirical-Bayes hierarchical model on the logit scale:
  phase II trial t of drug d:  y_t ~ N(theta_d + beta'x_t, v_t + sigma^2)      (v_t = binomial variance)
  drug:                        theta_d ~ N(mu, tau^2)                          (fitted on ALL included phase II trials)
  randomised arm of drug d:    r ~ N(theta_d + delta, v_r + omega^2)          (delta, omega fitted on the other drugs only)
Predictors compared: naive phase II value, naive + constant discount, shrinkage only, shrinkage + discount,
shrinkage + discount + measurement covariates (central reading, confirmation, MRI interval > 8 weeks).
Outputs: winners_curse_results.json, winners_curse_predictions.csv, winners_curse_table.csv"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

P23 = '../phase23/'
T = pd.read_csv(P23 + 'p23_trials.csv')
A = pd.read_csv(P23 + 'arms_pairs.csv')
out = {}
lg = lambda p: np.log(p / (1 - p))
ex = lambda x: 1 / (1 + np.exp(-x))


def logit_obs(pct, n):
    n = np.where(np.isfinite(n) & (n > 0), n, np.nanmedian(n))
    p = (pct / 100 * n + 0.5) / (n + 1)
    return lg(p), 1 / ((n + 1) * p * (1 - p))


# ---------- phase II trials ----------
T["pfs6"] = pd.to_numeric(T["pfs6"], errors="coerce")
T = T[(T["inc"].astype(str) == "True") & np.isfinite(T["pfs6"])].copy()
T['n'] = pd.to_numeric(T['n_enrolled'], errors='coerce')
T['drug'] = T['investigational'].astype(str).str.strip().str.lower()
T['y'], T['v'] = logit_obs(pd.to_numeric(T['pfs6']).to_numpy(float), T['n'].to_numpy(float))
T['x_central'] = T['central'].astype(str).eq('True').astype(float)
T['x_confirm'] = T['confirmation_required'].astype(str).str.lower().str.startswith('yes').astype(float)
iv = pd.to_numeric(T['interval'], errors='coerce')
T['x_long'] = (iv > 8).astype(float)
T['x_known'] = np.isfinite(iv).astype(float)
out['phase2_trials'] = int(len(T)); out['phase2_drugs'] = int(T['drug'].nunique())
XC = ['x_central', 'x_confirm', 'x_long']
T['x_bev'] = T['backbone'].astype(str).str.lower().str.contains('bevacizumab').astype(float)
T['x_mixed'] = T['population'].astype(str).str.lower().str.contains('mixed|anaplastic').astype(float)
XM = ['x_bev', 'x_mixed']
out['phase2_with_bev_backbone'] = int(T['x_bev'].sum()); out['phase2_mixed_population'] = int(T['x_mixed'].sum())


def fit_hyper(T, cols=()):
    """Marginal ML for mu, (beta), log tau, log sigma. Each drug's trials are jointly normal."""
    groups = [g for _, g in T.groupby('drug')]
    cols = list(cols); k = len(cols)

    def nll(par):
        mu, b, lt, ls = par[0], par[1:1 + k], par[1 + k], par[2 + k]
        t2, s2 = np.exp(2 * lt), np.exp(2 * ls)
        tot = 0.0
        for g in groups:
            y = g['y'].to_numpy() - mu - (g[cols].to_numpy() @ b if k else 0)
            C = np.diag(g['v'].to_numpy() + s2) + t2
            sign, ld = np.linalg.slogdet(C)
            tot += 0.5 * (ld + y @ np.linalg.solve(C, y))
        return tot
    x0 = np.r_[T['y'].mean(), np.zeros(k), np.log(0.5), np.log(0.3)]
    r = minimize(nll, x0, method='Nelder-Mead', options=dict(maxiter=40000, xatol=1e-7, fatol=1e-9))
    for _ in range(3):  # polish (Nelder-Mead can stop early with 5+ parameters)
        r = minimize(nll, r.x, method='Powell', options=dict(maxiter=40000, xtol=1e-7, ftol=1e-10))
    p = r.x
    return dict(mu=p[0], beta=p[1:1 + k], tau=float(np.exp(p[1 + k])), sigma=float(np.exp(p[2 + k])), cols=cols, nll=float(r.fun))


def drug_posterior(g, H):
    """Posterior N(m, s2) of theta_d at covariates 0 (arm-specific covariate offsets are added later)."""
    k = len(H['cols'])
    y = g['y'].to_numpy() - (g[H['cols']].to_numpy() @ H['beta'] if k else 0)
    w = 1 / (g['v'].to_numpy() + H['sigma'] ** 2)
    prec = 1 / H['tau'] ** 2 + w.sum()
    m = (H['mu'] / H['tau'] ** 2 + (w * y).sum()) / prec
    return m, 1 / prec


def drug_naive(g):
    w = 1 / g['v'].to_numpy()
    return (w * g['y'].to_numpy()).sum() / w.sum(), 1 / w.sum()


H0 = fit_hyper(T)
H1 = fit_hyper(T, XC)
H2 = fit_hyper(T, XM)
H3 = fit_hyper(T, XC + XM)
out['hyper'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in H0.items()}
out['hyper_cov'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in H1.items()}
out['hyper_casemix'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in H2.items()}
out['hyper_both'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in H3.items()}
print('hyper', out['hyper'], out['hyper_cov'], out['hyper_casemix'], out['hyper_both'], flush=True)

# ---------- randomised arms (unit = one randomised arm of a drug) ----------
A['drug'] = A['agent'].astype(str).str.strip().str.lower()
R = A.drop_duplicates(['drug', 'r_pmid', 'r_label']).copy()
R['r_n'] = pd.to_numeric(R['r_n'], errors='coerce')
R['ry'], R['rv'] = logit_obs(pd.to_numeric(R['r_pfs6']).to_numpy(float), R['r_n'].to_numpy(float))
R['x_bev'] = R['r_label'].astype(str).str.lower().str.contains('bevacizumab').astype(float)
R['go15'] = R['drug'].map(T.groupby('drug')['pfs6'].max() >= 15)
miss = sorted(set(R['drug']) - set(T['drug']))
out['rand_arms'] = int(len(R)); out['rand_drugs'] = int(R['drug'].nunique()); out['rand_drugs_without_phase2_rows'] = miss
R = R[R['drug'].isin(set(T['drug']))].reset_index(drop=True)
G = {d: g for d, g in T.groupby('drug')}


def fit_shift(m, s2, ry, rv, fix0=False):
    """ML for delta, omega given predictive means m, variances s2 (+rv)."""
    def nll(p):
        var = s2 + rv + np.exp(2 * p[1])
        return 0.5 * np.sum(np.log(var) + (ry - m - (0.0 if fix0 else p[0])) ** 2 / var)
    r = minimize(nll, [np.mean(ry - m), np.log(0.3)], method='Nelder-Mead')
    return r.x[0], float(np.exp(r.x[1]))


def predictions(R, mode):
    """Leave-one-drug-out predictions for every randomised arm."""
    base = {}
    for d in R['drug'].unique():
        if mode.startswith('naive'):
            base[d] = drug_naive(G[d])
        else:
            base[d] = drug_posterior(G[d], HM[mode])
    m = R['drug'].map(lambda d: base[d][0]).to_numpy()
    if not mode.startswith('naive'):
        H = HM[mode]
        tgt = {'x_central': np.ones(len(R)), 'x_confirm': np.ones(len(R)), 'x_long': np.zeros(len(R)), 'x_bev': R['x_bev'].to_numpy(), 'x_mixed': np.zeros(len(R))}
        for j, c in enumerate(H['cols']):
            m = m + H['beta'][j] * tgt[c]
    s2 = R['drug'].map(lambda d: base[d][1]).to_numpy()
    pm, pv = np.zeros(len(R)), np.zeros(len(R))
    for d in R['drug'].unique():
        te = (R['drug'] == d).to_numpy()
        if mode in ('naive', 'shrink', 'shrink+casemix'):
            dl, om = 0.0, fit_shift(m[~te], s2[~te], R["ry"].to_numpy()[~te], R["rv"].to_numpy()[~te], fix0=True)[1]
        else:
            dl, om = fit_shift(m[~te], s2[~te], R['ry'].to_numpy()[~te], R['rv'].to_numpy()[~te])
        pm[te] = m[te] + dl
        pv[te] = s2[te] + R['rv'].to_numpy()[te] + om ** 2
    return pm, pv


def score(R, pm, pv, sel):
    y = R['ry'].to_numpy()[sel]; m = pm[sel]; v = pv[sel]
    obs = R['r_pfs6'].to_numpy(float)[sel]; pred = 100 * ex(m)
    z80, z95 = norm.ppf(0.9), norm.ppf(0.975)
    return dict(arms=int(sel.sum()), drugs=int(R.loc[sel, 'drug'].nunique()),
                rmse_points=round(float(np.sqrt(np.mean((pred - obs) ** 2))), 2), mae_points=round(float(np.mean(np.abs(pred - obs))), 2),
                mean_error_points=round(float(np.mean(pred - obs)), 2),
                cover80=round(float(np.mean(np.abs(y - m) <= z80 * np.sqrt(v))), 3), cover95=round(float(np.mean(np.abs(y - m) <= z95 * np.sqrt(v))), 3),
                log_score=round(float(np.mean(norm.logpdf(y, m, np.sqrt(v)))), 3))


MODES = ['naive', 'naive+shift', 'shrink', 'shrink+shift', 'shrink+shift+cov', 'shrink+casemix', 'shrink+shift+casemix', 'shrink+shift+cov+casemix']
HM = {'shrink': H0, 'shrink+shift': H0, 'shrink+shift+cov': H1, 'shrink+casemix': H2, 'shrink+shift+casemix': H2, 'shrink+shift+cov+casemix': H3}
res, preds = {}, R[['drug', 'r_pmid', 'r_label', 'r_pfs6', 'r_derived', 'go15']].copy()
for sub, selfun in (('all arms', lambda R: np.ones(len(R), bool)), ('reported values only', lambda R: ~R['r_derived'].astype(str).eq('True').to_numpy())):
    Rs = R[selfun(R)].reset_index(drop=True)
    res[sub] = {}
    for mode in MODES:
        pm, pv = predictions(Rs, mode)
        go = Rs['go15'].fillna(False).to_numpy(bool)
        res[sub][mode] = dict(all=score(Rs, pm, pv, np.ones(len(Rs), bool)), go15=score(Rs, pm, pv, go),
                              below15=score(Rs, pm, pv, ~go) if (~go).sum() else None)
        if sub == 'all arms':
            preds[mode + '_pred'] = np.round(100 * ex(pm), 1)
            preds[mode + '_lo80'] = np.round(100 * ex(pm - norm.ppf(0.9) * np.sqrt(pv)), 1)
            preds[mode + '_hi80'] = np.round(100 * ex(pm + norm.ppf(0.9) * np.sqrt(pv)), 1)
        print(sub, mode, json.dumps(res[sub][mode]), flush=True)
out['loo_validation'] = res
preds['phase2_naive'] = preds['drug'].map(lambda d: round(float(100 * ex(drug_naive(G[d])[0])), 1))
preds['phase2_max'] = preds['drug'].map(T.groupby('drug')['pfs6'].max())
preds.to_csv('winners_curse_predictions.csv', index=False)

# full-data shift for the practical table
mm = np.array([drug_posterior(G[d], H0)[0] for d in R['drug']]); ss = np.array([drug_posterior(G[d], H0)[1] for d in R['drug']])
dl, om = fit_shift(mm, ss, R['ry'].to_numpy(), R['rv'].to_numpy())
out['shift_full'] = dict(delta_logit=float(dl), omega=om, odds_ratio=float(np.exp(dl)))

# ---------- practical table: a new drug with one single-arm trial ----------
rows = []
for n in (30, 45, 60, 90):
    for pct in (10, 15, 20, 25, 30, 40, 50):
        y, v = logit_obs(np.array([pct], float), np.array([n], float))
        w = 1 / (v[0] + H0['sigma'] ** 2); prec = 1 / H0['tau'] ** 2 + w
        m = (H0['mu'] / H0['tau'] ** 2 + w * y[0]) / prec
        s = np.sqrt(1 / prec)
        mr = m + dl
        rows.append(dict(n=n, observed_pfs6=pct, shrunk_phase2_pfs6=round(float(100 * ex(m)), 1),
                         expected_randomised_pfs6=round(float(100 * ex(mr)), 1),
                         ci80_lo=round(float(100 * ex(mr - 1.2816 * s)), 1), ci80_hi=round(float(100 * ex(mr + 1.2816 * s)), 1),
                         p_true_above_lomustine_10_9=round(float(1 - norm.cdf((lg(0.109) - mr) / s)), 3),
                         p_true_above_bev_31_4=round(float(1 - norm.cdf((lg(0.314) - mr) / s)), 3)))
pd.DataFrame(rows).to_csv('winners_curse_table.csv', index=False)
out['table_preview'] = rows[:7] + rows[14:21]

# case-mix version: glioblastoma-only trial, with or without a bevacizumab backbone (H2: x_bev, x_mixed)
b_bev = H2['beta'][0]
rows2 = []
for bev in (0, 1):
    for n in (30, 45, 60, 90):
        for pct in (10, 15, 20, 25, 30, 40, 50):
            y, v = logit_obs(np.array([pct], float), np.array([n], float))
            w = 1 / (v[0] + H2['sigma'] ** 2); prec = 1 / H2['tau'] ** 2 + w
            m = (H2['mu'] / H2['tau'] ** 2 + w * (y[0] - b_bev * bev)) / prec + b_bev * bev
            s = np.sqrt(1 / prec)
            rows2.append(dict(bevacizumab_backbone=bev, n=n, observed_pfs6=pct, expected_randomised_pfs6=round(float(100 * ex(m)), 1),
                              ci80_lo=round(float(100 * ex(m - 1.2816 * s)), 1), ci80_hi=round(float(100 * ex(m + 1.2816 * s)), 1),
                              p_above_lomustine_10_9=round(float(1 - norm.cdf((lg(0.109) - m) / s)), 3),
                              p_above_bev_31_4=round(float(1 - norm.cdf((lg(0.314) - m) / s)), 3)))
pd.DataFrame(rows2).to_csv('winners_curse_table_casemix.csv', index=False)
out['drug_share_of_variance'] = {k: round(H['tau'] ** 2 / (H['tau'] ** 2 + H['sigma'] ** 2), 3) for k, H in (('none', H0), ('casemix', H2))}
# ---------- temporal validation (fit on earlier evidence, predict later randomised arms) ----------
R['r_year'] = pd.to_numeric(R['r_year'], errors='coerce')
tv = {}
for cut in (2013, 2016):
    Tp = T[pd.to_numeric(T['year'], errors='coerce') < cut]
    te = (R['r_year'] >= cut).to_numpy()
    if te.sum() < 3 or (~te).sum() < 3:
        continue
    Hp = fit_hyper(Tp, XM)
    Gp = {d: g for d, g in Tp.groupby('drug')}
    rows_t = []
    for i in np.flatnonzero(te):
        d = R.loc[i, 'drug']
        g = Gp.get(d)
        if g is None or len(g) == 0:
            continue  # no phase II evidence for this drug before the cut-off
        m, s2 = drug_posterior(g, Hp)
        m = m + Hp['beta'][0] * R.loc[i, 'x_bev']
        nv = drug_naive(g)[0]
        rows_t.append(dict(arm=i, obs=float(R.loc[i, 'r_pfs6']), model=float(100 * ex(m)), naive=float(100 * ex(nv)),
                           z=float((R.loc[i, 'ry'] - m) / np.sqrt(s2 + R.loc[i, 'rv'] + om ** 2))))
    if rows_t:
        D = pd.DataFrame(rows_t)
        tv[str(cut)] = dict(phase2_trials_used=int(len(Tp)), test_arms=int(len(D)),
                            rmse_model=round(float(np.sqrt(np.mean((D['model'] - D['obs']) ** 2))), 2),
                            rmse_naive=round(float(np.sqrt(np.mean((D['naive'] - D['obs']) ** 2))), 2),
                            bias_model=round(float(np.mean(D['model'] - D['obs'])), 2), bias_naive=round(float(np.mean(D['naive'] - D['obs'])), 2),
                            cover80=round(float(np.mean(np.abs(D['z']) <= 1.2816)), 3))
out['temporal_validation'] = tv
print('temporal', json.dumps(tv), flush=True)
json.dump(out, open('winners_curse_results.json', 'w'), indent=1, default=float)
print('DONE', flush=True)
