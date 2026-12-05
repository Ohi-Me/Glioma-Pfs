"""Linkage table, control arms by type and population, and related tables.
1. Complete drug-linkage table: every go drug (phase II PFS6 >= 15%) with its phase II trials and every later randomised report,
   with phase, setting, primary endpoint, the extracted 'met' call, whether it counted as a success under the rules, the supporting
   quotation, and whether arm-level PFS6 was available (which explains the 12 drugs / 9 drugs / 22 pairs counts).
2. Control arms by treatment type (bevacizumab-containing, lomustine without bevacizumab, other), reported-only and reported-or-
   derived, with tau, I2, prediction intervals, leave-one-out range of the overall estimate, and by period (before 2015, 2015 on).
Writes linkage_table.csv, r5_results.json, controls_by_type.csv."""
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

exec(open('link.py', encoding='utf-8').read().split("P3['agents']")[0])   # agents(), BACKBONE


def inv(lst):
    out = set()
    for a in (lst if isinstance(lst, list) else [lst] if isinstance(lst, str) else []):
        out |= agents(str(a)) or {str(a).strip().lower()}
    return out - BACKBONE


tf = lambda x: str(x).strip().lower() in ('true', '1', 'yes')
yr = pd.read_csv('phase3_pubmed.csv', dtype={'pmid': str})[['pmid', 'year', 'title']].drop_duplicates('pmid').set_index('pmid')
R = []
for j in map(json.loads, open('llm_rand_final.jsonl', encoding='utf-8')):
    f = j['final'] or {}
    R.append(dict(pmid=j['pmid'], text_source=j['text_source'], year=yr.year.get(j['pmid']), title=yr.title.get(j['pmid']),
                  randomized=tf(f.get('is_randomized')), phase=str(f.get('phase')), setting=str(f.get('setting')).lower(),
                  experimental=f.get('experimental_agents'), control=f.get('control'), primary_endpoint=f.get('primary_endpoint'),
                  met_extracted=str(f.get('primary_endpoint_met')).lower(), quote=f.get('quote_primary_result'), inv=inv(f.get('experimental_agents'))))
R = pd.DataFrame(R)
from link_exclusions import keep_report, drop_agents   # hand-verified linkage corrections
R = R[R.pmid.map(keep_report)].copy()
R['inv'] = [drop_agents(p, s) for p, s in zip(R.pmid, R.inv)]
R['year'] = pd.to_numeric(R.year, errors='coerce')
R['eligible'] = R.randomized & R.phase.str.upper().str.contains('II')
NOT_EFF = r'\bMTD\b|maximum tolerated|well tolerated|tolerab|feasib|safety|toxicit|recommended phase'
R['met_rule'] = R.met_extracted.eq('yes') & ~R.quote.astype(str).str.contains(NOT_EFF, case=False, regex=True)

T = pd.read_csv('p23_trials.csv', dtype={'pmid': str})
T['invs'] = T.investigational.fillna('').map(lambda s: {x for x in s.split('|') if x})
A = pd.read_csv('p23_agents.csv')
P = pd.read_csv('arms_pairs.csv', dtype={'p2_pmid': str, 'r_pmid': str})
P = P[(P.p2_pfs6 > 0) & (P.r_pfs6 > 0)]
rows = []
for _, a in A[A.go15.astype(str).str.lower().eq('true')].iterrows():
    g = a.agent
    t2 = T[T.invs.map(lambda s: g in s)]
    yr0 = t2.year.min()
    later = R[R.eligible & R.inv.map(lambda s: g in s) & ((R.year >= yr0) | R.year.isna())]
    p2txt = '; '.join(f'PMID {r.pmid} ({int(r.year) if pd.notna(r.year) else "?"}): {r.pfs6:g}%' for _, r in t2.iterrows())
    for _, r in later.iterrows():
        multi = len(r.inv) > 2
        credited = bool(r.met_rule and (not multi or g in str(r.quote).lower()))
        pr = P[(P.agent == g) & (P.r_pmid == r.pmid)]
        rows.append({'drug': g, 'phase II trials (PMID, year, PFS6)': p2txt, 'randomised PMID': r.pmid, 'year': r.year, 'phase': r.phase, 'setting': r.setting,
                     'experimental drugs': '|'.join(map(str, r.experimental)) if isinstance(r.experimental, list) else r.experimental,
                     'control': r.control, 'primary endpoint': r.primary_endpoint, 'met (extracted)': r.met_extracted,
                     'success credited to drug': credited, 'supporting quotation': r.quote, 'arm-level PFS6 available': len(pr) > 0,
                     'pairs formed': len(pr), 'text source': r.text_source, 'title': r.title})
L = pd.DataFrame(rows)
L.to_csv('linkage_table.csv', index=False)
rec = L[L.setting.eq('recurrent')]
gop = P[P.go15.astype(str).str.lower().eq('true')]
cnt = dict(go_drugs=int(A.go15.astype(str).str.lower().eq('true').sum()), go_drugs_with_any_randomised=int(L.drug.nunique()),
           go_drugs_with_recurrent_randomised=int(rec.drug.nunique()), randomised_reports_recurrent=int(rec['randomised PMID'].nunique()),
           go_drugs_recurrent_success=int(rec.groupby('drug')['success credited to drug'].any().sum()),
           go_drugs_with_arm_pfs6_pairs=int(gop.agent.nunique()), go_pairs=len(gop),
           go_pairs_phase2_trials=int(gop.p2_pmid.nunique()), go_pairs_randomised_reports=int(gop.r_pmid.nunique()),
           drugs_recurrent=sorted(rec.drug.unique().tolist()), drugs_with_pairs=sorted(gop.agent.unique().tolist()))


# ---------- control arms by type
def pool(p, n):
    p = np.clip(np.asarray(p, float) / 100, .005, .995)
    n = np.asarray(n, float)
    y, v = np.log(p / (1 - p)), 1 / (n * p * (1 - p))
    k = len(y)
    if k < 2:
        return dict(k=k, values=[round(100 * float(x), 1) for x in p], patients=int(n.sum()))
    w = 1 / v
    mu_f = np.sum(w * y) / w.sum()
    Q = np.sum(w * (y - mu_f) ** 2)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (v + tau2)
    mu = np.sum(ws * y) / ws.sum()
    se = np.sqrt(max(np.sum(ws * (y - mu) ** 2) / (k - 1), 1e-12) / ws.sum())
    t = stats.t.ppf(.975, k - 1)
    ex = lambda x: round(float(100 / (1 + np.exp(-x))), 1)
    tp = stats.t.ppf(.975, max(k - 2, 1))
    return dict(k=k, patients=int(n.sum()), pooled=ex(mu), ci95=[ex(mu - t * se), ex(mu + t * se)],
                pi95=[ex(mu - tp * np.sqrt(tau2 + se ** 2)), ex(mu + tp * np.sqrt(tau2 + se ** 2))] if k >= 3 else None,
                tau=round(float(np.sqrt(tau2)), 3), I2=round(float(max(0, (Q - (k - 1)) / Q)) if Q > 0 else 0, 2),
                share_ge15=round(100 * float((p >= .15).mean()), 1), share_ge20=round(100 * float((p >= .20).mean()), 1),
                median=round(100 * float(np.median(p)), 1), range=[round(100 * float(p.min()), 1), round(100 * float(p.max()), 1)])


B = pd.read_csv('bench2_arms.csv', dtype={'id': str})
B = B[~B.duplicate_of_literature.astype(str).str.lower().eq('true')].dropna(subset=['n'])
B = B[B.n > 0].copy()
lit_year = pd.read_csv('arms_controls.csv', dtype={'pmid': str}).drop_duplicates('pmid').set_index('pmid').year
B['year'] = [lit_year.get(i) if s == 'literature' else np.nan for i, s in zip(B.id, B.source)]
B['type'] = B.ctype.map({'bevacizumab': 'bevacizumab-containing', 'lomustine+bevacizumab': 'bevacizumab-containing', 'lomustine': 'lomustine without bevacizumab', 'other': 'other'})
out = {}
for lab, col in (('reported_or_derived', 'pfs6_any'), ('reported_only', 'pfs6_rep')):
    d = B.dropna(subset=[col])
    r = {'all': pool(d[col], d.n)}
    for ty, g in d.groupby('type'):
        r[ty] = pool(g[col], g.n)
    nb = d[~d.type.eq('bevacizumab-containing')]
    r['all without bevacizumab'] = pool(nb[col], nb.n)
    loo = [pool(d.drop(i)[col], d.drop(i).n)['pooled'] for i in d.index] if len(d) > 3 else []
    r['all_leave_one_out_range'] = [min(loo), max(loo)] if loo else None
    for per, g in (('published before 2015', d[(d.source == 'literature') & (d.year < 2015)]), ('published 2015 or later', d[(d.source == 'literature') & (d.year >= 2015)]),
                   ('registry (posted results)', d[d.source == 'ctgov'])):
        r[per] = pool(g[col], g.n)
    out[lab] = r
B.to_csv('controls_by_type.csv', index=False)
json.dump(dict(linkage=cnt, controls=out), open('r5_results.json', 'w'), indent=1, default=str)
print(json.dumps(dict(linkage=cnt, controls=out), indent=1, default=str))
print('ALL DONE')
