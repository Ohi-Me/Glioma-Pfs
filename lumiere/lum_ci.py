"""LUMIERE all-scan estimates with patient-level bootstrap CIs (1000 resamples), both earliest-progression assumptions.
Reuses the definitions in thin.py (sections 1-3) without changing them."""
import json
import numpy as np
exec(open('thin.py').read().split('# ---------- 4.')[0])
res = {}
for L0 in (0., 12.):
    X = build('dense', np.random.default_rng(11))
    n = len(X)
    for at in (26, 52):
        for m, f in EST.items():
            pt = f(X, at)
            bs = [f(X[np.random.default_rng(5000 + b).integers(0, n, n)], at) for b in range(1000)]
            res[f'L0={L0:g} | {at} wk | {m}'] = dict(n=n, estimate=round(100 * pt, 1), ci95=[round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)])
            print(f'L0={L0:g}', at, m, res[f'L0={L0:g} | {at} wk | {m}'], flush=True)
ev = build('dense', np.random.default_rng(11))
res['records'] = dict(n=len(ev), progression_events=int(np.isfinite(ev[:, 1]).sum() - (ev[:, 2] > 0).sum()), death_events=int((ev[:, 2] > 0).sum()), censored=int((~np.isfinite(ev[:, 1])).sum()),
                      patients_in_demographics=len(surv), survival_missing=int(sum(not np.isfinite(v) for v in surv.values())))
print(res['records'])
json.dump(res, open('lum_ci.json', 'w'), indent=1)
print('ALL DONE')
