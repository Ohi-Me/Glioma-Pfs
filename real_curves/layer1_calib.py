"""Null calibration of the Layer 1 clustering test: pseudo-observed curves are drawn from each arm's smooth (no-clustering) null,
then tested exactly as the real curves. A calibrated test rejects about 5% of the time at alpha = 0.05."""
import json
import numpy as np
src = open('layer1.py').read()
exec(src.split('# ---- clustering ----')[0])
exec(src.split('# ---- clustering ----')[1].split('arms = sorted')[0])
SIMS, REPS = 1000, 300
arms = sorted(i for i in groups.get('rGBM', set()) if A[i]['interval_wk'])
trial = {i: paper(i) for i in arms}
P_arm, obs_r, nul_r = {}, {}, {}
for i in arms:
    iv, n = float(A[i]['interval_wk']) * 7, int(A[i]['n'])
    Ss = smooth_curve(C[i], iv)
    nul = sim_share(Ss, n, iv)                       # null reference distribution (1000)
    pseudo = sim_share(Ss, n, iv)[:REPS]             # pseudo-observed statistics under H0
    P_arm[i] = [(1 + (nul >= o).sum()) / (1 + len(nul)) for o in pseudo]
    obs_r[i], nul_r[i] = pseudo, nul
pa = np.array([P_arm[i] for i in arms])
trials = sorted(set(trial.values()))
TI = {t: [k for k, i in enumerate(arms) if trial[i] == t] for t in trials}
O = np.array([obs_r[i] for i in arms]); N = np.array([nul_r[i] for i in arms])
tr_o = np.array([O[TI[t]].mean(0) for t in trials]).mean(0)          # REPS pseudo trial-level statistics
tr_n = np.array([N[TI[t]].mean(0) for t in trials]).mean(0)          # null trial-level statistics
p_tr = np.array([(1 + (tr_n >= o).sum()) / (1 + len(tr_n)) for o in tr_o])
out = dict(reps=REPS, sims=SIMS, arm_level_rejection_at_05=dict(mean=float((pa <= .05).mean()), per_arm={i: round(float((np.array(P_arm[i]) <= .05).mean()), 3) for i in arms}),
           trial_level_rejection_at_05=float((p_tr <= .05).mean()), trial_level_rejection_at_01=float((p_tr <= .01).mean()))
print(json.dumps(out, indent=1))
json.dump(out, open('layer1_calib.json', 'w'), indent=1)
print('ALL DONE')
