"""Phase II -> randomised-trial analysis on the model-assisted extraction.
All values come from llm_*_final.jsonl (passes A/B with model adjudication) and are PROVISIONAL until two human reviewers
have verified them; the same script is re-run on the verified tables.
Analyses
  1. reporting of assessment procedures in included single-arm phase II trials (full-text reports), overall and by era;
  2. association of procedure features with reported PFS6 across trials (OLS with HC3 errors; adjusted for publication year);
  3. agent level: phase II 'go' (PFS6 >= 15%, NABTC; sensitivity >= 9%, NCCTG, and authors calling the agent promising)
     -> later randomised trial of the same agent (recurrent setting primary; any setting secondary) -> primary endpoint met;
     share of go agents later tested, share of tested agents that succeeded (Wilson 95% CI);
  4. procedure features of the phase II trials behind go agents whose randomised trials failed vs succeeded (descriptive,
     Fisher exact where counts allow).
Writes p23_results.json, p23_trials.csv, p23_agents.csv."""
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

SFX = os.environ.get('OUT_SUFFIX', '')
exec(open('link.py', encoding='utf-8').read().split("P3['agents']")[0])   # KNOWN, SUFFIX, CODE, ALIAS, BACKBONE, agents()


def load(fn):
    return pd.DataFrame([dict(doc_id=j['doc_id'], pmid=j['pmid'], text_source=j['text_source'], adjudicated=len(j['adjudicated_fields']), **(j['final'] or {}))
                         for j in map(json.loads, open(fn, encoding='utf-8'))])


def norm_agents(lst):
    out = set()
    for a in (lst if isinstance(lst, list) else [lst] if isinstance(lst, str) else []):
        out |= agents(str(a)) or {str(a).strip().lower()}
    return out


def tf(x):
    return str(x).strip().lower() in ('true', '1', 'yes')


def num(x):
    try:
        return float(re.findall(r'-?\d+(?:\.\d+)?', str(x))[0])
    except Exception:
        return np.nan


def wilson(k, n):
    if n == 0:
        return [None, None]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


L = pd.read_csv('phase2_links.csv', dtype={'pmid': str})[['pmid', 'year']]
T = load(os.environ.get('P2_FINAL', 'llm_phase2_final.jsonl')).merge(L, on='pmid', how='left')
if os.path.exists('n_overrides.csv'):   # hand-verified: n of the group in which PFS6 was estimated (n_check.py), not total enrolment
    NO = pd.read_csv('n_overrides.csv', dtype={'pmid': str}).set_index('pmid')['n_pfs6']
    T['n_enrolled_reported'] = T['n_enrolled']
    T['n_enrolled'] = [NO.get(str(p), n) for p, n in zip(T.pmid, T.n_enrolled)]
    T['n_glioblastoma'] = [NO[str(p)] if str(p) in NO.index and str(g) == str(r) else g
                           for p, g, r in zip(T.pmid, T.n_glioblastoma, T.n_enrolled_reported)]
R = load('llm_rand_final.jsonl').merge(pd.read_csv('phase3_pubmed.csv', dtype={'pmid': str})[['pmid', 'year']].drop_duplicates('pmid'), on='pmid', how='left')
for c in ('include', 'design', 'agents', 'backbone', 'pfs6_percent', 'mri_interval_weeks', 'reader', 'response_criteria', 'confirmation_required',
          'progression_date_definition', 'historical_benchmark_percent', 'historical_benchmark_source', 'authors_conclusion'):
    if c not in T:
        T[c] = None
for c in ('is_randomized', 'primary_endpoint_met', 'setting', 'experimental_agents'):
    if c not in R:
        R[c] = None
T['year'] = pd.to_numeric(T.year, errors='coerce')
R['year'] = pd.to_numeric(R.year, errors='coerce')
T['pfs6'] = T.pfs6_percent.map(num)
T['interval'] = T.mri_interval_weeks.map(num)
T['inc'] = T.include.map(tf) & T.design.astype(str).str.lower().ne('randomized') & T.pfs6.notna()
T['inv'] = T.agents.map(norm_agents).map(lambda s: s - BACKBONE)
T['central'] = T.reader.astype(str).str.lower().str.contains('central|both')
MISSING = r'^\s*$|not (stated|reported|specified|described|mentioned|available)|^(none|null|nan|unclear|unknown|n/?a)$'


def stated(col):
    return ~T[col].map(lambda v: v is None or (isinstance(v, float) and np.isnan(v))).astype(bool) & \
           ~T[col].astype(str).str.strip().str.lower().str.contains(MISSING, regex=True)


T['reader_stated'] = stated('reader')
T['criteria_stated'] = stated('response_criteria')
T['confirm_stated'] = stated('confirmation_required')
T['date_stated'] = stated('progression_date_definition')
T['interval_stated'] = T.interval.notna()
T['benchmark_stated'] = T.historical_benchmark_percent.map(num).notna() | stated('historical_benchmark_source')
T['rano_era'] = T.response_criteria.astype(str).str.contains('RANO')
T['era'] = pd.cut(T.year, [0, 2009, 2016, 3000], labels=['<=2009', '2010-2016', '>=2017'])
I = T[T.inc].copy()
out = dict(note='PROVISIONAL: model-assisted extraction, not yet verified by human reviewers',
           counts=dict(phase2_docs=len(T), included=len(I), included_fulltext=int((I.text_source == 'pmc_fulltext').sum()),
                       rand_docs=len(R), fields_adjudicated_phase2=int(T.adjudicated.sum()), fields_adjudicated_rand=int(R.adjudicated.sum())))

# 1. reporting
F = I[I.text_source == 'pmc_fulltext']
items = ['interval_stated', 'criteria_stated', 'reader_stated', 'confirm_stated', 'date_stated', 'benchmark_stated']
rep = {k: dict(n=len(F), k=int(F[k].sum()), pct=round(100 * F[k].mean(), 1) if len(F) else None, ci95=wilson(int(F[k].sum()), len(F))) for k in items}
rep_era = {str(e): {k: round(100 * g[k].mean(), 1) for k in items} | dict(n=len(g)) for e, g in F.groupby('era', observed=True)}
F_all6 = F[items].all(axis=1)
out['reporting_fulltext'] = dict(items=rep, by_era=rep_era, all_six_reported=dict(k=int(F_all6.sum()), n=len(F)),
                                 mean_items_reported=round(float(F[items].sum(1).mean()), 2) if len(F) else None)

# 2. procedures vs reported PFS6
D = I.dropna(subset=['pfs6', 'year']).copy()
D['long_interval'] = (D.interval > 8).astype(float)
D.loc[D.interval.isna(), 'long_interval'] = np.nan
X_cols = ['central', 'rano_era', 'year']


def ols(d, cols):
    d = d.dropna(subset=cols + ['pfs6'])
    X = np.column_stack([np.ones(len(d))] + [d[c].astype(float) for c in cols])
    y = d.pfs6.to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    h = np.sum(X @ XtXi * X, 1)
    V = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    se = np.sqrt(np.diag(V))
    p = 2 * stats.t.sf(np.abs(b / se), len(y) - X.shape[1])
    return dict(n=len(y), coef={c: dict(b=round(float(bb), 2), ci95=[round(float(bb - 1.96 * s), 2), round(float(bb + 1.96 * s), 2)], p=round(float(pp), 4))
                                for c, bb, s, pp in zip(['intercept'] + cols, b, se, p)})


out['pfs6_vs_procedures'] = dict(model_reader_criteria_year=ols(D, X_cols), model_with_interval=ols(D, ['long_interval'] + X_cols),
                                 median_pfs6_by_reader={str(k): round(float(v), 1) for k, v in D.groupby('central').pfs6.median().items()})

# 3. agent level
# eligible: randomised AND phase II, II/III or III (phase I dose-finding and 'other' designs are excluded)
if 'phase' not in R:
    R['phase'] = None
if 'quote_primary_result' not in R:
    R['quote_primary_result'] = None
R['rand'] = R.is_randomized.map(tf) & R.phase.astype(str).str.upper().str.contains('II')
# a 'met' call is rejected when the supporting quote is about dose finding, safety or feasibility, not efficacy
NOT_EFFICACY = r'\bMTD\b|maximum tolerated|well tolerated|tolerab|feasib|safety|toxicit|recommended phase'
R['ok'] = R.primary_endpoint_met.astype(str).str.lower().eq('yes') & \
          ~R.quote_primary_result.astype(str).str.contains(NOT_EFFICACY, case=False, regex=True)
R['recurrent'] = R.setting.astype(str).str.lower().eq('recurrent')
R['inv'] = R.experimental_agents.map(norm_agents).map(lambda s: s - BACKBONE)
from link_exclusions import keep_report, drop_agents   # hand-verified linkage corrections
R = R[R.pmid.map(keep_report)].copy()
R['inv'] = [drop_agents(p, s) for p, s in zip(R.pmid, R.inv)]
RR = R[R.rand]
rows = []
for g in sorted({a for s in I.inv for a in s}):
    ti = I[I.inv.map(lambda s: g in s)]
    yr0 = ti.year.min()
    later = RR[RR.inv.map(lambda s: g in s) & ((RR.year >= yr0) | RR.year.isna())].copy()
    # multi-arm / platform trials (>2 investigational agents): success is credited to this agent only if the quote names it
    later['ok_g'] = later.ok & later.apply(lambda r: len(r.inv) <= 2 or g in str(r.quote_primary_result).lower(), axis=1) if len(later) else False
    rec = later[later.recurrent]
    rows.append(dict(agent=g, n_phase2=len(ti), pfs6_max=ti.pfs6.max(), pfs6_median=ti.pfs6.median(), first_phase2=yr0,
                     go15=bool((ti.pfs6 >= 15).any()), go9=bool((ti.pfs6 >= 9).any()), promising=bool(ti.authors_conclusion.astype(str).str.lower().eq('promising').any()),
                     n_rand_any=len(later), n_rand_recurrent=len(rec), rand_any_success=bool(later.ok_g.any()) if len(later) else None,
                     rand_recurrent_success=bool(rec.ok_g.any()) if len(rec) else None, rand_pmids='|'.join(later.pmid),
                     success_pmids='|'.join(later[later.ok_g].pmid) if len(later) else '',
                     phase2_central_any=bool(ti.central.any()), phase2_interval_max=ti.interval.max(), phase2_rano=bool(ti.rano_era.any())))
A = pd.DataFrame(rows)
res = {}
for go in ('go15', 'go9', 'promising'):
    G = A[A[go]]
    for setting, col_n, col_s in (('recurrent', 'n_rand_recurrent', 'rand_recurrent_success'), ('any', 'n_rand_any', 'rand_any_success')):
        tested = G[G[col_n] > 0]
        succ = int(tested[col_s].fillna(False).astype(bool).sum())
        res[f'{go}_{setting}'] = dict(go_agents=len(G), later_randomised=len(tested), pct_tested=round(100 * len(tested) / max(len(G), 1), 1),
                                      succeeded=succ, pct_success=round(100 * succ / max(len(tested), 1), 1), success_ci95=wilson(succ, len(tested)),
                                      failed_agents=sorted(tested[~tested[col_s].fillna(False).astype(bool)].agent), succeeded_agents=sorted(tested[tested[col_s].fillna(False).astype(bool)].agent))
out['agent_level'] = res

# 4. procedures of go agents with failed vs successful randomised trials (any setting)
G = A[A.go15 & (A.n_rand_any > 0)].copy()
G['failed'] = ~G.rand_any_success.fillna(False).astype(bool)
cmp = {}
for f in ('phase2_central_any', 'phase2_rano'):
    tab = pd.crosstab(G.failed, G[f]).reindex(index=[False, True], columns=[False, True], fill_value=0)
    cmp[f] = dict(table=tab.values.tolist(), fisher_p=round(float(stats.fisher_exact(tab.values)[1]), 4) if tab.values.sum() else None)
cmp['phase2_pfs6_max_median'] = {('failed' if k else 'succeeded'): round(float(v), 1) for k, v in G.groupby('failed').pfs6_max.median().items()}
out['go_agents_failed_vs_succeeded'] = cmp

# audit: raw values behind the reporting items (full-text included trials) and every randomised 'success'
out['audit'] = dict(
    reporting_raw={c: F[c].astype(str).str.slice(0, 60).value_counts().head(12).to_dict() for c in
                   ('reader', 'response_criteria', 'confirmation_required', 'progression_date_definition', 'historical_benchmark_source', 'historical_benchmark_percent')},
    rand_eligible=int(R.rand.sum()), rand_met_raw=int(R.primary_endpoint_met.astype(str).str.lower().eq('yes').sum()), rand_met_kept=int((R.rand & R.ok).sum()),
    successes=R[R.rand & R.ok][['pmid', 'phase', 'setting', 'experimental_agents', 'quote_primary_result']].astype(str).to_dict('records'))
I.assign(investigational=I.inv.map(lambda s: '|'.join(sorted(s)))).drop(columns=['inv']).to_csv(f'p23_trials{SFX}.csv', index=False)
A.to_csv(f'p23_agents{SFX}.csv', index=False)
json.dump(out, open(f'p23_results{SFX}.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
print('ALL DONE')
