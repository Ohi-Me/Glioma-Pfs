"""LUMIERE schedule-thinning analysis: real scan intervals, and PFS at 26 and 52 weeks under thinned schedules by four estimators.
Each estimator under each thinned schedule is compared with standard Kaplan-Meier and with its own value on all rated studies.
No estimator is treated as a reference standard."""
import json
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize

D = 'data/'
R = pd.read_csv(D + 'LUMIERE-ExpertRating-v202211.csv')
R.columns = ['pt', 'date', 'lt3', 'nonmeas', 'rating', 'why']
R['rating'] = R['rating'].astype(str).str.strip()
R['wk'] = R['date'].map(lambda s: int(re.match(r'week-(\d+)', s).group(1)))
R = R[~R['rating'].isin(['Pre-Op', 'Post-Op', 'Post-Op/PD', 'None', 'nan'])].sort_values(['pt', 'wk'])
S = pd.read_csv(D + 'LUMIERE-Demographics_Pathology.csv')
surv = dict(zip(S['Patient'], pd.to_numeric(S['Survival time (weeks)'], errors='coerce')))
LM = (26, 52)
DEATH_WIN = 12  # death counts as a PFS event only within 12 weeks of the last scan (else censored at last scan)
out = {}

# ---------- 1. real scan-process facts ----------
P = {}
for pt, g in R.groupby('pt'):
    g = g.drop_duplicates('wk', keep='last')
    P[pt] = (g['wk'].to_numpy(float), g['rating'].to_numpy(), g['lt3'].notna().to_numpy())
iv = np.concatenate([np.diff(w) for w, _, _ in P.values() if len(w) > 1])
iv = iv[iv > 0]
first = np.array([w[0] for w, _, _ in P.values()])
fpd_rev, fpd_n, early_pd = 0, 0, 0
for w, r, l in P.values():
    k = np.flatnonzero(r == 'PD')
    if len(k):
        fpd_n += 1
        early_pd += bool(w[k[0]] <= 12)
        if any(x in ('SD', 'PR', 'CR') for x in r[k[0] + 1:]):
            fpd_rev += 1
q = lambda a: [float(np.percentile(a, p)) for p in (10, 25, 50, 75, 90)]
out['scan_process'] = dict(
    patients=len(P), followup_scans=int(sum(len(w) for w, _, _ in P.values())), intervals=int(len(iv)),
    interval_wk_p10_25_50_75_90=q(iv), interval_mean=float(iv.mean()), interval_cv=float(iv.std() / iv.mean()),
    frac_interval_6_10wk=float(((iv >= 6) & (iv <= 10)).mean()), frac_interval_11_13wk=float(((iv >= 11) & (iv <= 13)).mean()),
    frac_interval_gt16wk=float((iv > 16).mean()), first_followup_wk_p10_25_50_75_90=q(first),
    patients_with_PD=fpd_n, first_PD_later_reversed=fpd_rev, frac_first_PD_reversed=fpd_rev / max(fpd_n, 1),
    first_PD_within_12wk=early_pd)
print(json.dumps(out['scan_process'], indent=1), flush=True)


# ---------- 2. PFS records from a set of kept scans ----------
L0 = 0.


def record(w, r, keep, pt):
    """Return (L, R, exact) PFS interval in weeks from surgery. R=inf => right-censored at L."""
    w, r = w[keep], r[keep]
    if len(w) == 0:
        return (0., np.inf, False)
    k = np.flatnonzero(r == 'PD')
    if len(k):
        L = max(w[k[0] - 1] if k[0] > 0 else 0., min(L0, w[k[0]] - 1))
        return (L, w[k[0]], False)
    d = surv.get(pt, np.nan)
    if np.isfinite(d) and d >= w[-1] and d <= w[-1] + DEATH_WIN:
        return (d, d, True)
    return (w[-1], np.inf, False)


def thin_grid(w, T):
    """Keep the first real scan at or after each multiple of T weeks (a sparser schedule, real dates)."""
    keep = np.zeros(len(w), bool)
    for g in np.arange(T, w.max() + T, T):
        j = np.flatnonzero((w >= g - 1) & ~keep)
        if len(j) and w[j[0]] < g + T:
            keep[j[0]] = True
    return keep


SCHEMES = {'dense': lambda w, rng: np.ones(len(w), bool),
           "every 16 wk": lambda w, rng: thin_grid(w, 16), "every 24 wk": lambda w, rng: thin_grid(w, 24),
           'drop 25% at random': lambda w, rng: rng.random(len(w)) > .25,
           'every 2nd scan': lambda w, rng: (np.arange(len(w)) % 2) == 1}


def build(scheme, rng):
    recs = []
    for pt, (w, r, _) in P.items():
        x = record(w, r, SCHEMES[scheme](w, rng), pt)
        if x is not None:
            recs.append(x)
    return np.array([(a, b, c) for a, b, c in recs], float)


# ---------- 3. estimators of S(t) ----------
def km(t, e, at):
    o = np.lexsort((-e, t))
    t, e = t[o], e[o]
    s, n = 1., len(t)
    for i in range(len(t)):
        if t[i] > at:
            break
        if e[i]:
            s *= 1 - 1 / (n - i)
    return s


def est_km(X, at):  # standard: event at the detecting scan
    ev = np.isfinite(X[:, 1])
    return km(np.where(ev, X[:, 1], X[:, 0]), ev.astype(float), at)


def est_mid(X, at):
    ev = np.isfinite(X[:, 1])
    return km(np.where(ev, (X[:, 0] + np.where(ev, X[:, 1], 0)) / 2, X[:, 0]), ev.astype(float), at)


def est_turnbull(X, at, it=3000):
    L, Rr = X[:, 0], X[:, 1]
    ex = X[:, 2] > 0
    Lx = np.where(ex, L - 1e-6, L)
    pts = np.unique(np.r_[Rr[np.isfinite(Rr)], L[~np.isfinite(Rr)] + 1e-3])
    A = (pts[None] > Lx[:, None]) & (pts[None] <= np.where(np.isfinite(Rr), Rr, np.inf)[:, None])
    p = np.full(len(pts), 1 / len(pts))
    for _ in range(it):
        den = A @ p
        p_new = (A * p / den[:, None]).mean(0)
        if np.abs(p_new - p).max() < 1e-9:
            p = p_new
            break
        p = p_new
    return 1 - p[pts <= at].sum()


def est_weibull(X, at):
    L, Rr, ex = X[:, 0], X[:, 1], X[:, 2] > 0
    def nll(th):
        k, lam = np.exp(th)
        Sf = lambda t: np.exp(-(np.maximum(t, 0) / lam) ** k)
        f = k / lam * (np.maximum(L, 1e-3) / lam) ** (k - 1) * Sf(L)
        ll = np.where(ex, np.log(f + 1e-300),
                      np.where(np.isfinite(Rr), np.log(Sf(L) - Sf(np.where(np.isfinite(Rr), Rr, 0)) + 1e-300), np.log(Sf(L) + 1e-300)))
        return -ll.sum()
    th = minimize(nll, [np.log(1.5), np.log(40)], method='Nelder-Mead').x
    k, lam = np.exp(th)
    return float(np.exp(-(at / lam) ** k))


EST = {'KM (event at detecting scan)': est_km, 'Midpoint KM': est_mid, 'Turnbull NPMLE': est_turnbull,
       'Interval-censored Weibull': est_weibull}

# ---------- 4. thinning validation with patient bootstrap ----------
B = 400
rows = []
for L0 in (0., 12.):  # earliest possible progression: surgery, or 12 wk (RANO pseudoprogression window)
    base = {s: build(s, np.random.default_rng(11)) for s in SCHEMES}
    pts_n = len(base['dense'])
    for at in LM:
        ref = est_km(base['dense'], at)
        for s in SCHEMES:
            for m, f in EST.items():
                point = f(base[s], at)
                d1, d2 = [], []
                for b in range(B):
                    rb = np.random.default_rng(1000 + b)
                    ii = rb.integers(0, pts_n, pts_n)
                    Xs = build(s, rb)[ii] if s.startswith('drop') else base[s][ii]
                    v = f(Xs, at)
                    d1.append(v - est_km(base['dense'][ii], at))
                    d2.append(v - f(base['dense'][ii], at))
                d1, d2 = np.array(d1) * 100, np.array(d2) * 100
                rows.append(dict(L0=L0, landmark_wk=at, schedule=s, method=m, dense_KM_ref=round(ref * 100, 1),
                                 own_dense=round(f(base['dense'], at) * 100, 1), estimate=round(point * 100, 1),
                                 vs_denseKM=round(float(d1.mean()), 2), vs_denseKM_lo=round(float(np.percentile(d1, 2.5)), 2),
                                 vs_denseKM_hi=round(float(np.percentile(d1, 97.5)), 2),
                                 vs_own_dense=round(float(d2.mean()), 2), vs_own_lo=round(float(np.percentile(d2, 2.5)), 2),
                                 vs_own_hi=round(float(np.percentile(d2, 97.5)), 2)))
                print(rows[-1], flush=True)
T = pd.DataFrame(rows)
T.to_csv('thin_results.csv', index=False)
out['n_pfs_records'] = pts_n
out['kept_scans_per_patient'] = {s: float(np.mean([SCHEMES[s](w, np.random.default_rng(11)).sum() for w, _, _ in P.values()])) for s in SCHEMES}
json.dump(out, open('thin_facts.json', 'w'), indent=1)
pd.set_option('display.width', 220)
print(T.to_string(index=False))
print('ALL DONE')
