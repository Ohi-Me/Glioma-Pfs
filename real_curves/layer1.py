"""Layer 1: counts, digitisation accuracy, scan-date clustering with a schedule- and support-preserving null,
and landmark sensitivity. GBM arms are primary; meningioma arms are reported separately as exploratory.

Clustering statistic (per arm): share of the curve's total drop (days 0-200) that falls in a window from 4 days before to 8 days
after each protocol follow-up scan time k * interval, k >= 1 (no window at baseline).
Null (primary, 'smooth-curve'): the arm's own cumulative hazard is smoothed with a Gaussian kernel (sd = interval / 2), which keeps
the event-time distribution and follow-up support but removes structure at the scan period. n event times are drawn from it
(continuous detection), the empirical curve is formed on the same 3.5-day grid, and the statistic is recomputed. 4,000 sims per arm.
Null (sensitivity, 'phase'): the real curve is kept and the scan grid is shifted by a uniform random phase.
p-values: one-sided, (1 + #null >= obs) / (1 + sims)."""
import csv
import json

import numpy as np

rng = np.random.default_rng(2026)
GRID = np.arange(3.5, 365, 3.5)
A = {r['id']: r for r in csv.DictReader(open('arms.csv'))}
C = {r[0]: np.array(r[1:], float) for r in list(csv.reader(open('curves2.csv')))[1:]}
SIMS, W = 4000, GRID < 200
out = {}

# ---- counts ----
paper = lambda i: A[i]['fig'].split('__')[0]
groups = {}
for i, r in A.items():
    groups.setdefault(r['group'], set()).add(i)
out['counts'] = dict(arms_total=len(A), curves_digitised=len(C), papers=len({paper(i) for i in A}),
                     figures=len({A[i]['fig'] for i in A}),
                     by_group={g: dict(arms=len(v), papers=len({paper(i) for i in v})) for g, v in groups.items()})

# ---- digitisation accuracy vs reported PFS6 (gate: MAE <= 2 points) ----
acc = {}
for g in groups:
    e = [100 * float(np.interp(182.6, GRID, C[i])) - float(A[i]['pfs6_reported']) for i in groups[g] if A[i]['pfs6_reported'] not in ('', None)]
    e = np.array(e)
    if len(e):
        acc[g] = dict(n=len(e), bias=round(float(e.mean()), 2), MAE=round(float(abs(e).mean()), 2), max=round(float(abs(e).max()), 1), gate_2pts='PASS' if abs(e).mean() <= 2 else 'FAIL')
out['digitisation_vs_reported_PFS6'] = acc


# ---- clustering ----
def share(curve, iv, off=0.):
    d = np.maximum(-np.diff(np.r_[1, curve]), 0)[W]
    g = GRID[W] - 1.75 - off
    m = (((g % iv) >= iv - 4) | ((g % iv) <= 8)) & (g >= iv - 4)  # windows start at the first follow-up scan, not at baseline
    return d[m].sum() / max(d.sum(), 1e-9)


def smooth_curve(curve, iv):
    H = -np.log(np.clip(curve, 1e-3, 1))
    t = np.r_[-GRID[::-1], 0, GRID]
    Hx = np.r_[-H[::-1], 0, H]  # odd extension keeps H(0)=0
    sd = iv / 2
    K = np.exp(-.5 * ((t[:, None] - t[None]) / sd) ** 2)
    Hs = (K @ Hx) / K.sum(1)
    Hs = np.maximum.accumulate(np.maximum(Hs[len(GRID) + 1:], 0))
    return np.exp(-Hs)


def sim_share(Ss, n, iv):
    fine = np.r_[0, GRID]
    Sf = np.r_[1, Ss]
    u = rng.random((SIMS, n))
    T = np.interp(-u, -Sf, fine)  # inverse transform on piecewise-linear S
    T[u < Sf[-1]] = np.inf  # beyond follow-up
    cur = (T[:, :, None] > GRID[None, None]).mean(1)
    return np.array([share(c, iv) for c in cur])


arms = sorted(i for i in groups.get('rGBM', set()) if A[i]['interval_wk'])
res = {}
for i in arms:
    iv, n = float(A[i]['interval_wk']) * 7, int(A[i]['n'])
    obs = share(C[i], iv)
    nul = sim_share(smooth_curve(C[i], iv), n, iv)
    ph = np.array([share(C[i], iv, o) for o in rng.uniform(0, iv, SIMS)])
    res[i] = dict(trial=paper(i), interval_wk=iv / 7, n=n, observed=obs, null_smooth=nul, null_phase=ph)
O = np.array([res[i]['observed'] for i in arms])
NS = np.array([res[i]['null_smooth'] for i in arms])
NP = np.array([res[i]['null_phase'] for i in arms])
pv = lambda o, nul: float((1 + (nul >= o).sum()) / (1 + len(nul)))
trials = sorted({res[i]['trial'] for i in arms})
TI = {t: [k for k, i in enumerate(arms) if res[i]['trial'] == t] for t in trials}
tr_obs = np.array([O[TI[t]].mean() for t in trials])
tr_ns = np.array([NS[TI[t]].mean(0) for t in trials])
tr_np = np.array([NP[TI[t]].mean(0) for t in trials])
exc = tr_obs - tr_ns.mean(1)
bs = [exc[rng.integers(0, len(trials), len(trials))].mean() for _ in range(10000)]
out['clustering'] = dict(
    window='scan day -4 to +8; days 0-200', arms=len(arms), trials=len(trials), sims_per_arm=SIMS,
    arm_level=dict(observed_mean=float(O.mean()), null_smooth_mean=float(NS.mean()), p_smooth=pv(O.mean(), NS.mean(0)),
                   null_phase_mean=float(NP.mean()), p_phase=pv(O.mean(), NP.mean(0))),
    trial_level=dict(observed_mean=float(tr_obs.mean()), null_smooth_mean=float(tr_ns.mean()), p_smooth=pv(tr_obs.mean(), tr_ns.mean(0)),
                     null_phase_mean=float(tr_np.mean()), p_phase=pv(tr_obs.mean(), tr_np.mean(0)),
                     excess_share_mean=float(exc.mean()), excess_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]),
    per_arm={i: dict(trial=res[i]['trial'], interval_wk=res[i]['interval_wk'], n=res[i]['n'], observed=round(res[i]['observed'], 3),
                     null_smooth=round(float(res[i]['null_smooth'].mean()), 3), p_smooth=round(pv(res[i]['observed'], res[i]['null_smooth']), 4),
                     null_phase=round(float(res[i]['null_phase'].mean()), 3)) for i in arms})

# ---- landmark sensitivity (rGBM primary, MEN exploratory) ----
LMK = {'22 wk': 154, '24 wk': 168, '26 wk': 182, 'calendar 6 mo': 182.625, '28 wk': 196, '30 wk': 210}
lm = {}
for g, ids in groups.items():
    ids = sorted(ids)
    V = {k: np.array([100 * float(np.interp(d, GRID, C[i])) for i in ids]) for k, d in LMK.items()}
    rows = {}
    for a, b in (('24 wk', '26 wk'), ('26 wk', 'calendar 6 mo'), ('24 wk', 'calendar 6 mo'), ('22 wk', '30 wk')):
        d = np.abs(V[a] - V[b])
        bb = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        rows[f'{a} vs {b}'] = dict(n_arms=len(d), mean_abs_pts=round(float(d.mean()), 2), ci95=[round(float(np.percentile(bb, 2.5)), 2), round(float(np.percentile(bb, 97.5)), 2)],
                                   max_pts=round(float(d.max()), 1), share_ge5=round(float((d >= 5).mean()), 3))
    lm[g] = rows
out['landmarks'] = lm
json.dump(out, open('layer1_results.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != 'clustering'}, indent=1, default=float))
c = dict(out['clustering'])
c.pop('per_arm')
print(json.dumps(c, indent=1, default=float))
for i, v in out['clustering']['per_arm'].items():
    print(i, v)
print('ALL DONE')
