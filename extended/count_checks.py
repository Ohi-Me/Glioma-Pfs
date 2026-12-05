"""Agent-level consistency checks for the drug counts.
A. Selection-corrected go rule at agent level: the backtest in strengthen.py treats each investigational regimen string as a unit
   (49 regimens with PFS6 >= 15%), whereas the headline counts are per agent (54 agents, 12 tested and failed in recurrent disease).
   Here an agent is 'corrected go' if any regimen containing it is corrected go; all 54 go agents and all 12 failed agents are covered.
B. Populations at agent level: go agents (PFS6 >= 15% in a trial of that population) that were later tested and failed in recurrent
   disease, by population, with the overlap listed.
Reads ../phase23/p23_trials.csv, ../phase23/p23_agents.csv, ../phase23/p23_results.json, corrected_rule_backtest.csv.
Writes corrected_rule_agents.csv, count_checks.json."""
import json

import numpy as np
import pandas as pd

P23 = '../phase23/'
T = pd.read_csv(P23 + 'p23_trials.csv', dtype={'pmid': str})
T['pfs6'] = pd.to_numeric(T['pfs6'], errors='coerce')
T = T[(T['inc'].astype(str) == 'True') & np.isfinite(T['pfs6'])].copy()
T['reg'] = T['investigational'].fillna('').map(lambda s: str(s).strip().lower())
T['agents'] = T['reg'].map(lambda s: {x.strip() for x in str(s).split('|') if x.strip() and x.strip() != 'nan'})
T['mixed'] = T['population'].astype(str).str.lower().str.contains('mixed|anaplastic')
A = pd.read_csv(P23 + 'p23_agents.csv')
go54 = set(A[A['go15'].astype(str).str.lower() == 'true']['agent'].astype(str).str.lower())
P = json.load(open(P23 + 'p23_results.json'))
failed12 = set(P['agent_level']['go15_recurrent']['failed_agents'])
succ = set(P['agent_level']['go15_recurrent']['succeeded_agents'])
go_from_trials = set().union(*T[T['pfs6'] >= 15]['agents'])
out = dict(go_agents_p23=len(go54), go_agents_from_trials=len(go_from_trials), same_go_set=go54 == go_from_trials,
           only_in_p23=sorted(go54 - go_from_trials), only_in_trials=sorted(go_from_trials - go54),
           failed_recurrent=sorted(failed12), succeeded_recurrent=sorted(succ))

# A. corrected rule at agent level
B = pd.read_csv('corrected_rule_backtest.csv')
B['agents'] = B['drug'].map(lambda s: {x.strip() for x in str(s).split('|') if x.strip()})
rows = []
for g in sorted(go54):
    r = B[B['agents'].map(lambda s: g in s)]
    rows.append(dict(agent=g, regimens=' ; '.join(r['drug']), phase2_trials=int(r['phase2_trials'].sum()),
                     best_phase2_pfs6=float(r['best_phase2_pfs6'].max()) if len(r) else np.nan,
                     bevacizumab_backbone=bool(r['bevacizumab_backbone'].any()) if len(r) else None,
                     expected_randomised_pfs6=float(r['expected_randomised_pfs6'].max()) if len(r) else np.nan,
                     p_meaningful_gain=float(r['p_meaningful_gain'].max()) if len(r) else np.nan,
                     corrected_go=bool(r['corrected_go'].any()) if len(r) else None,
                     tested_and_failed_in_recurrent_rct=g in failed12, in_backtest=len(r) > 0))
G = pd.DataFrame(rows).sort_values(['p_meaningful_gain', 'agent'], ascending=[False, True])
G.to_csv('corrected_rule_agents.csv', index=False)
ff = G[G['tested_and_failed_in_recurrent_rct']]
out['corrected_rule_agents'] = dict(regimens_go15=int(len(B)), go_agents=int(len(G)), agents_missing_from_backtest=sorted(G[~G['in_backtest']]['agent']),
                                    corrected_go_agents=int(G['corrected_go'].fillna(False).sum()), failed_agents=int(len(ff)),
                                    failed_stopped=int((~ff['corrected_go'].fillna(False).astype(bool)).sum()),
                                    failed_stopped_list=sorted(ff[~ff['corrected_go'].fillna(False).astype(bool)]['agent']),
                                    failed_kept_list=sorted(ff[ff['corrected_go'].fillna(False).astype(bool)]['agent']))

# B. populations at agent level
pops = {}
for name, g in (('glioblastoma-only', T[~T['mixed']]), ('mixed high-grade glioma', T[T['mixed']])):
    go_p = set().union(*g[g['pfs6'] >= 15]['agents']) if (g['pfs6'] >= 15).any() else set()
    pops[name] = dict(trials=int(len(g)), go_agents=len(go_p), go_tested_failed_recurrent=sorted(go_p & failed12), n_failed=len(go_p & failed12))
ov = set(pops['glioblastoma-only']['go_tested_failed_recurrent']) & set(pops['mixed high-grade glioma']['go_tested_failed_recurrent'])
pops['overlap'] = sorted(ov)
pops['union'] = len(set(pops['glioblastoma-only']['go_tested_failed_recurrent']) | set(pops['mixed high-grade glioma']['go_tested_failed_recurrent']))
out['populations_agent_level'] = pops
json.dump(out, open('count_checks.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
