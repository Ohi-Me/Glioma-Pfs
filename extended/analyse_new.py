"""Second-model agreement, Europe PMC additions (PRISMA counts),
risk-of-bias pre-fill summary and PFS vs OS surrogacy. Writes analyse_new_results.json + CSV tables."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

P23 = '../phase23/'
out = {}


def rj(fn):
    return [json.loads(x) for x in open(fn, encoding='utf-8')] if os.path.exists(fn) else []


def norm(x):
    if isinstance(x, list):
        return '|'.join(sorted(str(y).strip().lower() for y in x))
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    return '' if x is None else str(x).strip().lower()


def num(x):
    try:
        return float(str(x).replace('%', '').strip())
    except Exception:
        return np.nan


def kappa(a, b):
    a, b = pd.Series(a, dtype=str), pd.Series(b, dtype=str)
    cats = sorted(set(a) | set(b))
    po = float(np.mean(a.values == b.values))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


# ---------- main vs second model ----------
CAT2 = ['is_trial_report', 'phase', 'design', 'population', 'include', 'primary_endpoint_met', 'authors_conclusion', 'response_criteria',
        'confirmation_required', 'reader']
NUM2 = ['n_enrolled', 'n_glioblastoma', 'pfs6_percent', 'historical_benchmark_percent', 'mri_interval_weeks']
CATR = ['is_randomized', 'phase', 'setting', 'primary_endpoint_met']
NUMR = ['n_randomized', 'os_hr', 'pfs_hr']
ag = {}
T0 = pd.read_csv(P23 + 'p23_trials.csv'); T0['inc'] = T0['inc'].astype(str) == 'True'
inc_ids = set('p2_' + T0[T0['inc']]['pmid'].astype(str))
for kind, CAT, NUM in (('phase2', CAT2, NUM2), ('rand', CATR, NUMR)):
    A = {j['doc_id']: j['final'] for j in rj(P23 + f'llm_{kind}_final.jsonl')}
    B = {j['doc_id']: j['final'] for j in rj(f'llm2/llm_{kind}_final.jsonl')}
    ids = sorted(set(A) & set(B))
    if not ids:
        continue
    res = {'documents': len(ids)}
    for k in CAT:
        po, kp = kappa([norm(A[i].get(k)) for i in ids], [norm(B[i].get(k)) for i in ids])
        res[k] = dict(agreement=round(po, 3), kappa=round(kp, 3))
    for k in NUM:
        a = np.array([num(A[i].get(k)) for i in ids]); b = np.array([num(B[i].get(k)) for i in ids])
        both = np.isfinite(a) & np.isfinite(b); none = ~np.isfinite(a) & ~np.isfinite(b)
        tol = 1.0 if 'percent' in k else (0.5 if k in ('mri_interval_weeks', 'os_hr', 'pfs_hr') else 0.5)
        res[k] = dict(both_reported=int(both.sum()), both_missing=int(none.sum()), one_missing=int((~both & ~none).sum()),
                      agree_within_tol=round(float(np.mean(np.abs(a[both] - b[both]) <= tol)), 3) if both.any() else None,
                      exact_or_both_missing=round(float(np.mean((both & (np.abs(a - b) <= tol)) | none)), 3))
    if kind == 'phase2':
        sub = [i for i in ids if i in inc_ids]
        res['included_trials_compared'] = len(sub)
        res['included_by_second_model'] = int(sum(norm(B[i].get('include')) == 'true' for i in sub))
        a = np.array([num(A[i].get('pfs6_percent')) for i in sub]); b = np.array([num(B[i].get('pfs6_percent')) for i in sub])
        ok = np.isfinite(a) & np.isfinite(b)
        res['included_pfs6_within_1pt'] = round(float(np.mean(np.abs(a[ok] - b[ok]) <= 1)), 3) if ok.any() else None
        res['included_pfs6_go15_agree'] = round(float(np.mean((a[ok] >= 15) == (b[ok] >= 15))), 3) if ok.any() else None
        rep = {}
        for k, lab in (('reader', 'reader stated'), ('confirmation_required', 'confirmation stated'), ('response_criteria', 'criteria stated')):
            sa = np.mean([norm(A[i].get(k)) not in ('', 'not stated') for i in sub]); sb = np.mean([norm(B[i].get(k)) not in ('', 'not stated') for i in sub])
            rep[lab] = dict(main=round(float(sa), 3), second=round(float(sb), 3))
        res['reporting_shares_included'] = rep
    ag[kind] = res
out['second_model_agreement'] = ag

# ---------- Europe PMC additions ----------
log = json.load(open('epmc_log.json')) if os.path.exists('epmc_log.json') else {}
E2 = rj('epmc/llm_phase2_final.jsonl'); ER = rj('epmc/llm_rand_final.jsonl')
new2 = [j for j in E2 if norm(j['final'].get('include')) == 'true' and np.isfinite(num(j['final'].get('pfs6_percent')))]
newr = [j for j in ER if norm(j['final'].get('is_randomized')) == 'true' and norm(j['final'].get('setting')) == 'recurrent']
T = T0.copy()
go_drugs = {str(s).strip().lower() for s in T[(T['inc'] == True) & (pd.to_numeric(T['pfs6'], errors='coerce') >= 15)]['investigational'] if isinstance(s, str) and s.strip()}  # noqa: E712
rows = []
for j in new2:
    f = j['final']
    rows.append(dict(kind='phase2', id=j['pmid'], text_source=j['text_source'], agents=norm(f.get('agents')), pfs6=num(f.get('pfs6_percent')),
                     n=num(f.get('n_enrolled')), population=f.get('population'), reader=f.get('reader'), confirmation=f.get('confirmation_required')))
for j in newr:
    f = j['final']
    ag_ = norm(f.get('experimental_agents'))
    rows.append(dict(kind='rand_recurrent', id=j['pmid'], text_source=j['text_source'], agents=ag_, met=f.get('primary_endpoint_met'),
                     go_drug=any(g in str(ag_) for g in go_drugs)))
pd.DataFrame(rows).to_csv('epmc_new_eligible.csv', index=False)
out['europe_pmc'] = dict(search=log, screened_phase2=len(E2), screened_rand=len(ER), new_eligible_phase2=len(new2),
                         new_randomised_recurrent=len(newr),
                         new_randomised_recurrent_go_drug=int(sum(r.get('go_drug', False) for r in rows)),
                         new_randomised_recurrent_go_drug_met=int(sum(r.get('go_drug', False) and norm(r.get('met')) == 'yes' for r in rows)),
                         new_phase2_pfs6_median=float(np.median([r['pfs6'] for r in rows if r['kind'] == 'phase2'])) if new2 else None)

# ---------- risk-of-bias pre-fill ----------
X2 = {j['doc_id']: (j['parsed'] or {}) for j in rj('extra/extra_phase2.jsonl')}
XR = {j['doc_id']: (j['parsed'] or {}) for j in rj('extra/extra_rand.jsonl')}
src = {j['doc_id']: j['text_source'] for j in rj(P23 + 'llm_phase2_final.jsonl')}
rob = {}
ITEMS2 = ['clearly_stated_aim', 'consecutive_or_all_eligible_enrolled', 'endpoints_prespecified', 'unbiased_assessment', 'follow_up_adequate',
          'loss_to_follow_up_under_5pct', 'sample_size_calculation', 'industry_funding']
sub = [i for i in inc_ids if i in X2]
for scope, ids in (('included phase II, all', sub), ('included phase II, full text', [i for i in sub if src.get(i) == 'pmc_fulltext'])):
    if ids:
        r = {k: round(float(np.mean([norm(X2[i].get(k)) == 'yes' for i in ids])), 3) for k in ITEMS2}
        r['registered_or_protocol'] = round(float(np.mean([norm(X2[i].get('prospective_protocol_or_registration')) not in ('', 'not stated') for i in ids])), 3)
        r['n'] = len(ids)
        rob[scope] = r
ITEMSR = ['random_sequence_described', 'allocation_concealment_described', 'outcome_assessment_central_or_blinded', 'intention_to_treat',
          'attrition_reported', 'industry_funding']
RF = {j['doc_id']: j['final'] for j in rj(P23 + 'llm_rand_final.jsonl')}
import sys
sys.path.insert(0, P23)
from link_exclusions import keep_report   # hand-verified: drops a meningioma trial and non-primary reports
rec = [i for i in XR if i in RF and norm(RF[i].get('setting')) == 'recurrent' and norm(RF[i].get('is_randomized')) == 'true'
       and keep_report(str(i).split('_', 1)[-1])]
if rec:
    r = {k: round(float(np.mean([norm(XR[i].get(k)) == 'yes' for i in rec])), 3) for k in ITEMSR}
    r['open_label'] = round(float(np.mean([norm(XR[i].get('blinding')) == 'open-label' for i in rec])), 3)
    r['n'] = len(rec)
    rob['randomised, recurrent'] = r
out['risk_of_bias_prefill'] = rob
pd.DataFrame([dict(doc_id=i, **{k: X2[i].get(k) for k in ITEMS2}) for i in sub]).to_csv('rob_phase2_prefill.csv', index=False)

# ---------- PFS vs OS ----------
sur = {}
Ti = T[T['inc'] == True].copy()  # noqa: E712
Ti['doc'] = 'p2_' + Ti['pmid'].astype(str)
Ti['os'] = Ti['doc'].map(lambda i: num(X2.get(i, {}).get('median_os_months')))
Ti['os12'] = Ti['doc'].map(lambda i: num(X2.get(i, {}).get('os12_percent')))
Ti['pfs6'] = pd.to_numeric(Ti['pfs6'], errors='coerce'); Ti['n'] = pd.to_numeric(Ti['n_enrolled'], errors='coerce')
d = Ti[np.isfinite(Ti['os']) & np.isfinite(Ti['pfs6']) & (Ti['os'] > 0) & (Ti['pfs6'] > 0) & (Ti['pfs6'] < 100)]
if len(d) >= 10:
    lp = np.log(d['pfs6'] / (100 - d['pfs6'])); lo = np.log(d['os']); w = d['n'].fillna(d['n'].median())
    m = np.polyfit(lp, lo, 1, w=np.sqrt(w))
    pred = np.polyval(m, lp)
    r2 = 1 - np.sum(w * (lo - pred) ** 2) / np.sum(w * (lo - np.average(lo, weights=w)) ** 2)
    sur['phase2_arm_level'] = dict(trials=int(len(d)), weighted_R2_logitPFS6_vs_logOS=round(float(r2), 3),
                                   spearman=round(float(stats.spearmanr(d['pfs6'], d['os']).statistic), 3),
                                   slope_logOS_per_logit=round(float(m[0]), 3))
    d[['pmid', 'n', 'pfs6', 'os', 'os12']].to_csv('surrogacy_phase2.csv', index=False)
hr = pd.DataFrame([dict(id=i, os_hr=num(f.get('os_hr')), pfs_hr=num(f.get('pfs_hr')), setting=norm(f.get('setting'))) for i, f in RF.items()])
hr = hr[np.isfinite(hr['os_hr']) & np.isfinite(hr['pfs_hr']) & (hr['os_hr'] > 0) & (hr['pfs_hr'] > 0)]
for scope, h in (('all randomised', hr), ('recurrent', hr[hr['setting'] == 'recurrent'])):
    if len(h) >= 6:
        rr = stats.pearsonr(np.log(h['pfs_hr']), np.log(h['os_hr']))
        sur[f'trial_level_{scope}'] = dict(trials=int(len(h)), R2_logHR=round(float(rr.statistic ** 2), 3), r=round(float(rr.statistic), 3),
                                           ci95_r=[round(float(x), 3) for x in rr.confidence_interval()])
out['surrogacy'] = sur
json.dump(out, open('analyse_new_results.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:6000], flush=True)
print('DONE', flush=True)
