"""Layer 1 sensitivity and calibration.
(a) Observed data: smoothing width sd in {interval/4, /2, x1, x1.5} by scan window in {(-2,+4), (-4,+8), (-7,+7), (-4,+14)} days;
    plus one arm per trial (largest arm) instead of trial-level averaging.
(b) False-positive rate: synthetic arms with continuous (assessment-free) progression times from parametric distributions,
    with or without random censoring, are put through the full test. Data are not generated from the test's own null.
(c) Detection: the same synthetic arms with progression recorded at the next scheduled scan (+/- 3 days jitter)."""
import csv
import json
import multiprocessing as mp

import numpy as np

GRID = np.arange(3.5, 365, 3.5)
W = GRID < 200
A = {r['id']: r for r in csv.DictReader(open('arms.csv'))}
C = {r[0]: np.array(r[1:], float) for r in list(csv.reader(open('curves2.csv')))[1:]}
paper = lambda i: A[i]['fig'].split('__')[0]
ARMS = sorted(i for i, r in A.items() if r['group'] == 'rGBM' and r['interval_wk'])


def share(curve, iv, win):
    d = np.maximum(-np.diff(np.r_[1, curve]), 0)[W]
    t = GRID[W] - 1.75
    g = t % iv
    m = ((g >= iv - win[0]) | (g <= win[1])) & (t >= iv - win[0])  # windows start at the first follow-up scan, not at baseline
    return d[m].sum() / max(d.sum(), 1e-9)


def smooth(curve, sd):
    H = -np.log(np.clip(curve, 1e-3, 1))
    t = np.r_[-GRID[::-1], 0, GRID]
    Hx = np.r_[-H[::-1], 0, H]
    K = np.exp(-.5 * ((t[:, None] - t[None]) / sd) ** 2)
    Hs = (K @ Hx) / K.sum(1)
    return np.exp(-np.maximum.accumulate(np.maximum(Hs[len(GRID) + 1:], 0)))


def null_shares(Ss, n, iv, win, sims, rng):
    Sf = np.r_[1, Ss]
    u = rng.random((sims, n))
    T = np.interp(-u, -Sf, np.r_[0, GRID])
    T[u < Sf[-1]] = np.inf
    cur = (T[:, :, None] > GRID[None, None]).mean(1)
    return np.array([share(c_, iv, win) for c_ in cur])


def test_curve(curve, n, iv, sdf, win, sims, rng):
    return share(curve, iv, win), null_shares(smooth(curve, iv * sdf), n, iv, win, sims, rng)


def km_curve(T, E):
    o = np.argsort(T)
    T, E = T[o], E[o]
    s, out, j, atrisk = 1., np.ones(len(GRID)), 0, len(T)
    for k, g in enumerate(GRID):
        while j < len(T) and T[j] <= g:
            if E[j]:
                s *= 1 - 1 / atrisk
            atrisk -= 1
            j += 1
        out[k] = s
    return out


def draw(name, r, n):
    if name == 'exponential':
        return r.exponential(90 / np.log(2), n)
    if name == 'Weibull k=0.7':
        return 120 * r.weibull(.7, n)
    if name == 'Weibull k=1.5':
        return 130 * r.weibull(1.5, n)
    if name == 'log-logistic':
        u = r.random(n)
        return 90 * (u / (1 - u)) ** (1 / 1.6)
    t = r.exponential(300, n)  # piecewise: low hazard to day 60, then high
    late = t > 60
    t[late] = 60 + r.exponential(70, late.sum())
    return t


def synth_job(a):
    name, cens, n, ivw, mode, reps, sims, seed = a
    r = np.random.default_rng(seed)
    iv = ivw * 7
    p = []
    for _ in range(reps):
        T = draw(name, r, n)
        if mode == 'scan-detected':
            T = np.ceil(T / iv) * iv + r.uniform(-3, 3, n)
        E = np.ones(n, bool)
        if cens:
            Cc = r.uniform(0, 400, n)
            E = T <= Cc
            T = np.minimum(T, Cc)
        obs, nul = test_curve(km_curve(T, E), n, iv, .5, (4, 8), sims, r)
        p.append((1 + (nul >= obs).sum()) / (1 + sims))
    p = np.array(p)
    return dict(distribution=name, censoring='random, about 30%' if cens else 'none', n=n, interval_wk=ivw, mode=mode,
                reject_05=float((p <= .05).mean()), reject_01=float((p <= .01).mean()), reps=reps)


def obs_job(a):
    sdf, win, seed = a
    r = np.random.default_rng(seed)
    res = {i: test_curve(C[i], int(A[i]['n']), float(A[i]['interval_wk']) * 7, sdf, win, 2000, r) for i in ARMS}
    trials = sorted({paper(i) for i in ARMS})
    tr_o = np.array([np.mean([res[i][0] for i in ARMS if paper(i) == t]) for t in trials])
    tr_n = np.array([np.mean([res[i][1] for i in ARMS if paper(i) == t], 0) for t in trials])
    exc = tr_o - tr_n.mean(1)
    bs = [exc[r.integers(0, len(exc), len(exc))].mean() for _ in range(5000)]
    big = {t: max((i for i in ARMS if paper(i) == t), key=lambda i: int(A[i]['n'])) for t in trials}
    o1 = np.array([res[big[t]][0] for t in trials])
    n1 = np.array([res[big[t]][1] for t in trials]).mean(0)
    return dict(smoothing_sd=f'{sdf:g} x interval', window=f'-{win[0]} to +{win[1]} d', observed=float(tr_o.mean()), expected=float(tr_n.mean()),
                excess=float(exc.mean()), excess_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                p_trial=float((1 + (tr_n.mean(0) >= tr_o.mean()).sum()) / 2001),
                one_arm_per_trial=dict(observed=float(o1.mean()), expected=float(n1.mean()), p=float((1 + (n1 >= o1.mean()).sum()) / 2001)))


if __name__ == '__main__':
    pool = mp.Pool(8)
    grid = [(s, w) for s in (.25, .5, 1., 1.5) for w in ((2, 4), (4, 8), (7, 7), (4, 14))]
    obs = pool.map(obs_job, [(s, w, 100 + k) for k, (s, w) in enumerate(grid)])
    for o in obs:
        print(o, flush=True)
    conds = [(d, c, n, iv, m) for d in ('exponential', 'Weibull k=0.7', 'Weibull k=1.5', 'log-logistic', 'piecewise (hazard rises at 60 d)')
             for c in (False, True) for n in (25, 100) for iv in (6, 8) for m in ('continuous', 'scan-detected')]
    syn = pool.map(synth_job, [(*cd, 150, 400, 1000 + k) for k, cd in enumerate(conds)])
    for s in syn:
        print(s, flush=True)
    cont = [s['reject_05'] for s in syn if s['mode'] == 'continuous']
    det = [s['reject_05'] for s in syn if s['mode'] == 'scan-detected']
    summ = dict(false_positive_05=dict(conditions=len(cont), mean=float(np.mean(cont)), min=float(np.min(cont)), max=float(np.max(cont))),
                detection_05=dict(conditions=len(det), mean=float(np.mean(det)), min=float(np.min(det)), max=float(np.max(det))))
    print(summ)
    json.dump(dict(observed_grid=obs, synthetic=syn, summary=summ), open('layer1_sens.json', 'w'), indent=1)
    print('ALL DONE')
