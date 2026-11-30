"""LUMIERE sensitivity analyses for the thinning experiment (Kaplan-Meier at the detecting study, change vs all rated studies).
Varies: grid tolerance and grid phase of the thinned schedules; random-loss rate; every third study; death rule
(window 8, 12 or 26 weeks after the last rated study, or deaths censored); earliest progression at surgery or 12 weeks.
Deaths are exact events in every estimator. 300 patient resamples per scenario."""
import json
import numpy as np
exec(open('thin.py').read().split('# ---------- 4.')[0])
g = globals()


def thin_grid2(w, T, tol=1., phase=0.):
    keep = np.zeros(len(w), bool)
    for gp in np.arange(T + phase, w.max() + T, T):
        j = np.flatnonzero((w >= gp - tol) & ~keep)
        if len(j) and w[j[0]] < gp + T:
            keep[j[0]] = True
    return keep


SC = {'16-weekly (tolerance 1 wk, phase 0)': lambda w, r: thin_grid2(w, 16),
      '16-weekly, tolerance 0 wk': lambda w, r: thin_grid2(w, 16, 0.),
      '16-weekly, tolerance 3 wk': lambda w, r: thin_grid2(w, 16, 3.),
      '16-weekly, grid starts +4 wk': lambda w, r: thin_grid2(w, 16, 1., 4.),
      '16-weekly, grid starts +8 wk': lambda w, r: thin_grid2(w, 16, 1., 8.),
      '24-weekly (tolerance 1 wk, phase 0)': lambda w, r: thin_grid2(w, 24),
      '24-weekly, grid starts +8 wk': lambda w, r: thin_grid2(w, 24, 1., 8.),
      'every 2nd study': lambda w, r: (np.arange(len(w)) % 2) == 1,
      'every 3rd study': lambda w, r: (np.arange(len(w)) % 3) == 2,
      '10% random loss': lambda w, r: r.random(len(w)) > .10,
      '25% random loss': lambda w, r: r.random(len(w)) > .25,
      '40% random loss': lambda w, r: r.random(len(w)) > .40}
RULES = {'death window 12 wk (primary)': (12., False), 'death window 8 wk': (8., False), 'death window 26 wk': (26., False), 'deaths censored': (12., True)}
orig_record = record


def make_record(win, cens_death):
    def rec(w, r, keep, pt):
        x = orig_record(w, r, keep, pt)
        if cens_death and x is not None and x[2]:
            return (w[keep][-1], np.inf, False)
        return x
    return rec


out = []
for rule, (win, cd) in RULES.items():
    for L0v in (0., 12.):
        g['DEATH_WIN'], g['L0'] = win, L0v
        g['record'] = make_record(win, cd)
        dense = np.array([x for x in (g['record'](w, r, np.ones(len(w), bool), pt) for pt, (w, r, _) in P.items()) if x is not None], float)
        n = len(dense)
        for nm, f in SC.items():
            if rule != 'death window 12 wk (primary)' and nm not in ('16-weekly (tolerance 1 wk, phase 0)', 'every 2nd study', '24-weekly (tolerance 1 wk, phase 0)', '25% random loss'):
                continue
            if L0v == 12. and rule != 'death window 12 wk (primary)':
                continue
            for at in (26, 52):
                d = []
                for b in range(300):
                    rb = np.random.default_rng(7000 + b)
                    ii = rb.integers(0, n, n)
                    th = np.array([g['record'](w, r, f(w, rb), pt) for pt, (w, r, _) in P.items()], float)
                    d.append(est_km(th[ii], at) - est_km(dense[ii], at))
                d = np.array(d) * 100
                row = dict(death_rule=rule, earliest_progression_wk=L0v, schedule=nm, landmark_wk=at, all_study_KM=round(100 * est_km(dense, at), 1),
                           change_mean=round(float(d.mean()), 1), ci95=[round(float(np.percentile(d, 2.5)), 1), round(float(np.percentile(d, 97.5)), 1)])
                out.append(row)
                print(row, flush=True)
json.dump(out, open('lum_sens.json', 'w'), indent=1)
print('ALL DONE')
