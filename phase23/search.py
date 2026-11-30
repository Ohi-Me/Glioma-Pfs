"""Revision R2, step 1: candidate pull for the phase II -> phase III analysis.
Question: do agents that 'beat' the PFS6 benchmark in single-arm phase II trials of recurrent glioblastoma succeed in later
randomised trials, and are assessment procedures (MRI interval, criteria, reader, landmark) linked to the calls that failed?
This step only retrieves and pre-codes records for screening by two reviewers; it decides nothing.
Writes:
  phase2_candidates.csv  PubMed phase II recurrent high-grade glioma reports mentioning 6-month PFS (abstract-level pre-coding)
  phase3_pubmed.csv      PubMed randomised phase II/III and phase III glioblastoma trial reports (any line of therapy)
  ctgov_phase3.csv       ClinicalTrials.gov interventional phase 3 glioblastoma studies (interventions, status, dates)
  search_log.json        exact queries, counts and run date"""
import datetime
import json
import re
import time

import pandas as pd
import requests

import pm

Q2 = ('("glioblastoma"[tiab] OR "high-grade glioma"[tiab] OR "malignant glioma"[tiab] OR "gliosarcoma"[tiab]) '
      'AND (recurrent[tiab] OR recurrence[tiab] OR progressive[tiab] OR relapsed[tiab] OR refractory[tiab]) '
      'AND ("phase II"[tiab] OR "phase 2"[tiab] OR "Clinical Trial, Phase II"[pt]) '
      'AND ("progression-free"[tiab] OR PFS[tiab]) '
      'AND ("6-month"[tiab] OR "six-month"[tiab] OR "6 months"[tiab] OR "six months"[tiab] OR PFS6[tiab] OR "PFS-6"[tiab] OR "PFS 6"[tiab] OR "6-mo"[tiab]) '
      'NOT (review[pt] OR "systematic review"[tiab] OR meta-analysis[pt])')
Q3 = ('("glioblastoma"[tiab] OR "high-grade glioma"[tiab] OR "malignant glioma"[tiab]) '
      'AND ("Clinical Trial, Phase III"[pt] OR "phase III"[tiab] OR "phase 3"[tiab] OR ("Randomized Controlled Trial"[pt] AND ("phase II"[tiab] OR "phase 2"[tiab]))) '
      'AND (randomized[tiab] OR randomised[tiab] OR "Randomized Controlled Trial"[pt]) '
      'NOT (review[pt] OR meta-analysis[pt] OR "systematic review"[tiab] OR protocol[ti] OR "secondary analysis"[ti] OR "post hoc"[tiab])')

PF6 = re.compile(r'(?:PFS[- ]?6|6[- ]?(?:month|mo)s?[- ]PFS|(?:6|six)[- ]month[s]? progression[- ]free survival(?: rate)?|PFS (?:rate )?at (?:6|six) months?)'
                 r'[^.%]{0,60}?(\d{1,2}(?:\.\d)?)\s?%', re.I)
NN = re.compile(r'(\d{2,3})\s+(?:evaluable |eligible |enrolled |adult )?patients', re.I)


def code(ab, title, types):
    t = (title + ' ' + ab)
    m = PF6.search(t)
    n = NN.search(ab)
    return dict(
        pfs6_pct=float(m.group(1)) if m else None, pfs6_snippet=t[max(0, m.start() - 60):m.end() + 20] if m else '',
        n_patients=int(n.group(1)) if n else None,
        randomized=bool(re.search(r'randomi[sz]ed|Randomized Controlled Trial', t + types, re.I)),
        single_arm=bool(re.search(r'single[- ]arm|open[- ]label,? (?:single|non-?randomi)|non-?randomi[sz]ed|one[- ]arm', t, re.I)),
        mri_interval=';'.join(sorted(set(x.group(0) for x in re.finditer(r'every (?:\d+|two|four|six|eight|twelve) weeks', t, re.I)))),
        criteria=';'.join(sorted(set(x.group(0) for x in re.finditer(r'\b(?:RANO 2\.0|iRANO|mRANO|RANO|Macdonald|RECIST|volumetric)\b', t)))),
        central_review=bool(re.search(r'central(?:ly)? (?:review|read|assess)|independent (?:radiolog|review|central)', t, re.I)),
        benchmark_cited=bool(re.search(r'historical|Lamborn|Wong|Ballman|NABTC|NCCTG|15\s?%|9\s?%', t, re.I)))


log = dict(run_date=datetime.date.today().isoformat(), queries={})
out = {}
for name, q in (('phase2', Q2), ('phase3', Q3)):
    c, ids, tr = pm.search(q, 3000)
    log['queries'][name] = dict(query=q, count=c, retrieved=len(ids), translation=tr)
    recs = pm.fetch(ids)
    for r in recs:
        r.update(code(r['abstract'], r['title'], r['types']))
    out[name] = pd.DataFrame(recs)
    print(name, c, len(recs), flush=True)

p2 = out['phase2']
p2['likely_single_arm_phase2'] = (~p2.randomized) | p2.single_arm
p2.to_csv('phase2_candidates.csv', index=False)
out['phase3'].to_csv('phase3_pubmed.csv', index=False)

# ClinicalTrials.gov v2: interventional phase 3 glioblastoma studies
API = 'https://clinicaltrials.gov/api/v2/studies'
rows, tok = [], None
while True:
    q = {'query.cond': 'glioblastoma', 'filter.advanced': 'AREA[Phase](PHASE3) AND AREA[StudyType]INTERVENTIONAL', 'pageSize': 200}
    if tok:
        q['pageToken'] = tok
    for k in range(5):
        try:
            j = requests.get(API, params=q, timeout=90, headers={'User-Agent': 'research-client'}).json()
            break
        except Exception:
            time.sleep(10 * (k + 1))
    else:
        raise RuntimeError('ctgov')
    for s in j.get('studies', []):
        ps = s['protocolSection']
        idm, st, ds = ps['identificationModule'], ps.get('statusModule', {}), ps.get('designModule', {})
        arms = ps.get('armsInterventionsModule', {}).get('interventions', [])
        rows.append(dict(nct=idm['nctId'], title=idm.get('briefTitle', ''), status=st.get('overallStatus', ''),
                         phase='|'.join(ds.get('phases', [])), allocation=ds.get('designInfo', {}).get('allocation', ''),
                         enrollment=ds.get('enrollmentInfo', {}).get('count'), start=st.get('startDateStruct', {}).get('date', ''),
                         primary_completion=st.get('primaryCompletionDateStruct', {}).get('date', ''), has_results=s.get('hasResults', False),
                         interventions='|'.join(f"{a.get('type', '')}:{a.get('name', '')}" for a in arms),
                         conditions='|'.join(ps.get('conditionsModule', {}).get('conditions', [])),
                         primary_outcomes='|'.join(o.get('measure', '') for o in ps.get('outcomesModule', {}).get('primaryOutcomes', []))))
    tok = j.get('nextPageToken')
    if not tok:
        break
ct = pd.DataFrame(rows)
ct.to_csv('ctgov_phase3.csv', index=False)
log['ctgov_phase3_count'] = len(ct)

p2s = p2[p2.likely_single_arm_phase2]
log['summary'] = dict(phase2_records=len(p2), phase2_likely_single_arm=int(len(p2s)), phase2_with_pfs6_value=int(p2s.pfs6_pct.notna().sum()),
                      phase2_pfs6_ge15=int((p2s.pfs6_pct >= 15).sum()), phase2_central_review=int(p2s.central_review.sum()),
                      phase2_benchmark_cited=int(p2s.benchmark_cited.sum()), phase3_pubmed=len(out['phase3']), ctgov_phase3=len(ct))
json.dump(log, open('search_log.json', 'w'), indent=1)
print(json.dumps(log['summary'], indent=1))
print('ALL DONE')
