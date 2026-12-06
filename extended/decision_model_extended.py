"""Decision model on an extended grid (2-50% of drugs active, odds ratios 1.25-3.0). PROVISIONAL inputs from the model-assisted extraction.
Question: under the assessment procedures actually used in single-arm recurrent-glioblastoma phase II trials and the 15% PFS6 bar,
what share of 'go' decisions are false positives, how much of the observed phase II -> randomised drop does the model reproduce,
and how much would a contemporary or procedure-matched benchmark help?
Reference scale = how a modern randomised trial measures PFS6 (central reader, confirmation required, 8-weekly MRI).
Inputs (all from this project):
  - procedure mix of phase II trials: p23_trials.csv (included trials): central-reader share, confirmation share, MRI interval, n;
  - local vs central reader: pooled Layer 3 ratio 1.35 (95% CI 1.11-1.64);
  - missing confirmation: ratio between 1.06 (CFB-GBM) and 1.54 (Layer 3 pooled), uniform on the log scale;
  - schedule: log-ratio slope per week of interval from MU-Glioma-Post / LUMIERE thinning, uniform 0.015-0.025 per week, centred at 8 weeks;
  - control (null-agent) PFS6 on the reference scale: pooled control arms, 20.0% (13.6-28.5), logit-normal;
  - between-trial heterogeneity (patient selection etc.): logit SD tau in {0.2, 0.4};
  - prior share of truly active agents pi in {0.05, 0.10, 0.20, 0.30}; active effect = odds ratio {1.5, 2.0} on PFS6;
  - randomised trial: success probability 0.80 if active, 0.025 if null.
Go rules: (a) observed PFS6 >= 15%; (b) single-stage design H0 15%, one-sided alpha 0.10 (exact binomial); (c) same design with H0 20%
(contemporary bar); (d) procedure-matched phase II (reference procedure) with H0 20%.
Calibration: observed randomised success of go agents and observed drop ratio, read from p23_results.json and arms_results.json.
Writes decision_results.json, decision_grid.csv."""
import json

import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(20261204)
OUTER, INNER = int(__import__("os").environ.get("OUTER", "200")), 20000
import os as _os
MS = float(_os.environ.get("MEAS_SCALE", "1"))        # 0 = no measurement inflation; 1 = measured effects; 2 = doubled (log scale)
P0M = float(_os.environ.get("P0_MEAN", "0.20"))       # true control PFS6 (centre)
PACT = float(_os.environ.get("P_ACTIVE_SUCCESS", "0.80"))

# ---- procedure mix from the included phase II trials
P2 = pd.read_csv('../phase23/p23_trials.csv', dtype={'pmid': str})
_AG = json.load(open('../phase23/p23_results.json'))['agent_level']
N_REC, S_REC = _AG['go15_recurrent']['later_randomised'], _AG['go15_recurrent']['succeeded']
N_ANY, S_ANY = _AG['go15_any']['later_randomised'], _AG['go15_any']['succeeded']
_GP = json.load(open('../phase23/arms_results.json'))['A_shrinkage']['go15_pairs']
OBS_TXT = dict(go_success_recurrent=f'{S_REC}/{N_REC}', go_success_any=f'{S_ANY}/{N_ANY}', drop_ratio=f"{_GP['geo_mean_ratio_rand_over_phase2']:.2f} ({_GP['ci95_cluster_boot'][0]:.2f}-{_GP['ci95_cluster_boot'][1]:.2f})")
P2 = P2[P2.inc.astype(str).str.lower().eq('true')]
import os
SFX = os.environ.get('OUT_SUFFIX', '')
if os.environ.get('FT_ONLY'):   # sensitivity: procedure shares from full-text reports only (abstracts rarely state them)
    P2 = P2[P2.text_source.eq('pmc_fulltext')]
share_central = float(P2.central.astype(str).str.lower().eq('true').mean())
share_confirm = float(P2.confirmation_required.astype(str).str.lower().eq('yes').mean())
iv = pd.to_numeric(P2.interval, errors='coerce').dropna().to_numpy(float)
iv = iv[(iv >= 2) & (iv <= 26)]
nn = pd.to_numeric(P2.n_glioblastoma, errors='coerce').fillna(pd.to_numeric(P2.n_enrolled, errors='coerce')).dropna().to_numpy(float)
nn = nn[(nn >= 10) & (nn <= 300)].astype(int)
facts = dict(phase2_trials=len(P2), share_central=round(share_central, 3), share_confirmation=round(share_confirm, 3),
             interval_weeks_median=float(np.median(iv)) if len(iv) else None, interval_n=len(iv), n_median=float(np.median(nn)) if len(nn) else None)

logit = lambda p: np.log(p / (1 - p))
expit = lambda x: 1 / (1 + np.exp(-x))


def kcrit(n, p0, alpha=.10):
    """smallest k with P(X >= k | p0) <= alpha"""
    k = np.arange(n + 1)
    sf = stats.binom.sf(k - 1, n, p0)
    return int(k[np.argmax(sf <= alpha)])


KC15 = np.array([kcrit(n, .15) if n >= 1 else 0 for n in range(301)])
KC20 = np.array([kcrit(n, .20) if n >= 1 else 0 for n in range(301)])
rows = []
for tau in (0.2, 0.4):
    for OR in (1.25, 1.5, 2.0, 3.0):
        for pi in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
            acc = {r: dict(go=[], ppv=[], succ=[], drop=[], drop_sel=[]) for r in 'abcd'}
            for _ in range(OUTER):
                # parameter uncertainty (outer)
                f_reader = np.exp(MS * rng.normal(np.log(1.35), (np.log(1.64) - np.log(1.11)) / 3.92))
                f_conf = np.exp(MS * rng.uniform(np.log(1.06), np.log(1.54)))
                slope = MS * rng.uniform(0.015, 0.025)
                p0 = expit(rng.normal(logit(P0M), (logit(.285) - logit(.136)) / 3.92))
                # agents and trials (inner)
                active = rng.random(INNER) < pi
                mu = logit(p0) + np.where(active, np.log(OR), 0.)            # agent truth, reference scale
                p_ph2_true = expit(mu + rng.normal(0, tau, INNER))          # phase II trial population
                p_rand_true = expit(mu + rng.normal(0, tau, INNER))         # randomised trial population
                central = rng.random(INNER) < share_central
                conf = rng.random(INNER) < share_confirm
                I = rng.choice(iv, INNER) if len(iv) else np.full(INNER, 8.)
                infl = np.where(central, 1., f_reader) * np.where(conf, 1., f_conf) * np.exp(slope * (I - 8))
                n = rng.choice(nn, INNER) if len(nn) else np.full(INNER, 40)
                x_typ = rng.binomial(n, np.clip(p_ph2_true * infl, 0, .97))
                x_ref = rng.binomial(n, p_ph2_true)
                obs_typ, obs_ref = x_typ / n, x_ref / n
                GO = dict(a=obs_typ >= .15, b=x_typ >= KC15[n], c=x_typ >= KC20[n], d=x_ref >= KC20[n])
                OBS = dict(a=obs_typ, b=obs_typ, c=obs_typ, d=obs_ref)
                for r, g in GO.items():
                    if g.sum() == 0:
                        continue
                    ppv = active[g].mean()
                    acc[r]['go'].append(g.mean())
                    acc[r]['ppv'].append(ppv)
                    acc[r]['succ'].append(ppv * PACT + (1 - ppv) * .025)
                    acc[r]['drop'].append(p_rand_true[g].mean() / OBS[r][g].mean())          # randomised arm / phase II observed
                    acc[r]['drop_sel'].append(p_rand_true[g].mean() / p_ph2_true[g].mean())  # part from a new trial population
            for r, a in acc.items():
                q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if len(v) else None
                succ = np.array(a['succ'])
                rows.append(dict(tau=tau, OR=OR, pi=pi, rule=r, p_go=round(float(np.mean(a['go'])), 3),
                                 ppv=round(float(np.mean(a['ppv'])), 3), ppv_ui=q(a['ppv']),
                                 false_go_share=round(1 - float(np.mean(a['ppv'])), 3),
                                 rand_success=round(float(succ.mean()), 3), rand_success_ui=q(succ),
                                 lik_observed_recurrent=round(float(np.mean(stats.binom.pmf(S_REC, N_REC, succ))), 4),
                                 lik_observed_any=round(float(np.mean(stats.binom.pmf(S_ANY, N_ANY, succ))), 4),
                                 drop_ratio=round(float(np.mean(a['drop'])), 3), drop_ui=q(a['drop']),
                                 drop_selection_part=round(float(np.mean(a['drop_sel'])), 3)))
G = pd.DataFrame(rows)
G.to_csv(f'decision_grid{SFX}.csv', index=False)

# mean inflation of PFS6 in a typical phase II trial (procedure mix only)
infl_draws = []
for _ in range(4000):
    f_reader = np.exp(rng.normal(np.log(1.35), (np.log(1.64) - np.log(1.11)) / 3.92))
    f_conf = np.exp(rng.uniform(np.log(1.06), np.log(1.54)))
    slope = rng.uniform(0.015, 0.025)
    c = rng.random(2000) < share_central
    k = rng.random(2000) < share_confirm
    I = rng.choice(iv, 2000) if len(iv) else np.full(2000, 8.)
    infl_draws.append(np.mean(np.where(c, 1., f_reader) * np.where(k, 1., f_conf) * np.exp(slope * (I - 8))))
infl_draws = np.array(infl_draws)
base = G[(G.tau == 0.4) & (G.OR == 2.0) & (G.pi == 0.10)].set_index('rule')
out = dict(note='PROVISIONAL: inputs partly from model-assisted extraction; decision model is illustrative',
           inputs=facts | dict(reader_ratio='1.35 (1.11-1.64)', confirmation_ratio='uniform-log 1.06-1.54', schedule_slope_per_week='0.015-0.025',
                               control_pfs6='20.0% (13.6-28.5)', tau=[0.2, 0.4], OR=[1.5, 2.0], pi=[0.05, 0.1, 0.2, 0.3]),
           mean_inflation_typical_phase2=dict(mean=round(float(infl_draws.mean()), 3), ui95=[round(float(np.percentile(infl_draws, 2.5)), 3), round(float(np.percentile(infl_draws, 97.5)), 3)]),
           observed=OBS_TXT,
           headline_tau0p4_OR2_pi0p10={r: base.loc[r].to_dict() for r in base.index},
           best_calibrated_by_observed_recurrent=G.sort_values('lik_observed_recurrent', ascending=False).head(6).to_dict('records'),
           rule_comparison_mean_over_grid=G.groupby('rule')[['p_go', 'ppv', 'false_go_share', 'rand_success', 'drop_ratio']].mean().round(3).to_dict('index'))
json.dump(out, open(f'decision_results{SFX}.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
print('ALL DONE')
