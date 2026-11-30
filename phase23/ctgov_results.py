"""Revision R4, item 2b (CPU): arm-level PFS results posted on ClinicalTrials.gov (API v2) for randomised phase II/III glioma trials.
For each study with posted results: arm groups (type, interventions) and every outcome about progression-free survival that gives
either a 6-month rate (percent, probability or participants without progression at 6 months / 24-26 weeks) or a median in months.
Writes ctgov_arms.csv and ctgov_log.json."""
import json
import re
import time

import pandas as pd
import requests

URL = 'https://clinicaltrials.gov/api/v2/studies'


def get(params, tries=4):
    for k in range(tries):
        try:
            r = requests.get(URL, params=params, timeout=90, headers={'User-Agent': 'research-client'})
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(3 * (k + 1))
    return None


studies, tok = [], None
while True:
    p = {'query.cond': 'glioblastoma OR "high grade glioma" OR "malignant glioma" OR gliosarcoma',
         'filter.advanced': 'AREA[DesignAllocation]RANDOMIZED AND (AREA[Phase]PHASE2 OR AREA[Phase]PHASE3)',
         'aggFilters': 'results:with', 'pageSize': 100, 'format': 'json'}
    if tok:
        p['pageToken'] = tok
    j = get(p)
    if not j:
        break
    studies += j.get('studies', [])
    tok = j.get('nextPageToken')
    if not tok:
        break
SIX = re.compile(r'\b(6|six)[ -]?months?\b|\b(24|26)[ -]?weeks?\b|PFS[- ]?6\b|PFS6|6-month|6 mo\b', re.I)
REC = re.compile(r'recurren|progressi|relaps|refractor|second[- ]line|first recurrence', re.I)
CTL = re.compile(r'active_comparator|placebo_comparator|no_intervention|sham', re.I)
rows = []
for s in studies:
    ps = s.get('protocolSection', {})
    rs = s.get('resultsSection', {})
    nct = ps.get('identificationModule', {}).get('nctId')
    title = ps.get('identificationModule', {}).get('officialTitle') or ps.get('identificationModule', {}).get('briefTitle') or ''
    conds = ' '.join(ps.get('conditionsModule', {}).get('conditions', []))
    summ = ps.get('descriptionModule', {}).get('briefSummary', '')
    recurrent = bool(REC.search(title + ' ' + conds)) or bool(re.search(r'recurrent (glioblastoma|gbm|glioma)', summ, re.I))
    tc = title + ' ' + conds
    gbm_only = bool(re.search(r'glioblastoma|\bgbm\b|gliosarcoma', tc, re.I)) and not re.search(
        r'anaplastic|grade (3|iii)\b|high[- ]grade glioma|malignant glioma|astrocytoma|oligodendro', tc, re.I)
    phase = '|'.join(ps.get('designModule', {}).get('phases', []))
    arms = {a.get('label', '').strip().lower(): a for a in ps.get('armsInterventionsModule', {}).get('armGroups', [])}
    for om in rs.get('outcomeMeasuresModule', {}).get('outcomeMeasures', []):
        ot = (om.get('title') or '') + ' ' + (om.get('timeFrame') or '') + ' ' + (om.get('description') or '')[:400]
        if not re.search(r'progression[- ]free|PFS', ot, re.I):
            continue
        unit = (om.get('unitOfMeasure') or '').lower()
        ptype = (om.get('paramType') or '').upper()
        kind = None
        if SIX.search(om.get('title', '') + ' ' + (om.get('timeFrame') or '')) and re.search(r'percent|%|probab|proportion|participants|rate', unit + ' ' + ot, re.I) and ptype != 'MEDIAN':
            kind = 'pfs6'
        elif ptype == 'MEDIAN' and re.search(r'month|week|day', unit):
            kind = 'median'
        if not kind:
            continue
        groups = {g['id']: g for g in om.get('groups', [])}
        denom = {}
        for dn in om.get('denoms', []):
            for c in dn.get('counts', []):
                try:
                    denom[c['groupId']] = float(c['value'])
                except Exception:
                    pass
        for cl in om.get('classes', []):
            for cat in cl.get('categories', []):
                for m in cat.get('measurements', []):
                    try:
                        v = float(m.get('value'))
                    except Exception:
                        continue
                    gid = m.get('groupId')
                    gt = (groups.get(gid, {}).get('title') or '').strip()
                    a = arms.get(gt.lower()) or next((x for k, x in arms.items() if k and (k in gt.lower() or gt.lower() in k)), {})
                    n = denom.get(gid)
                    pfs6 = med = None
                    if kind == 'pfs6':
                        # unit order matters: 'percentage of participants' is a percentage, not a count
                        if re.search(r'percent|%', unit):
                            pfs6 = 100 * v if (v <= 1 and v != int(v) and re.search(r'probab|proportion', ot, re.I)) else v
                        elif 'participant' in unit and n and v == int(v) and not re.search(r'probab|proportion|fraction', unit):
                            pfs6 = 100 * v / n                     # whole-number count of participants
                        elif re.search(r'probab|proportion|fraction|rate', unit) or v <= 1:
                            pfs6 = 100 * v if v <= 1 else v
                        else:
                            pfs6 = v
                        if pfs6 is not None and not (0 <= pfs6 <= 100):
                            pfs6 = None                            # impossible value: leave out rather than guess
                        if re.search(r'progress(ed|ion) (at|by|within)|with progression|events?', om.get('title', ''), re.I) and not re.search(r'free|without', om.get('title', ''), re.I):
                            pfs6 = 100 - pfs6     # outcome counted progressions, not progression-free
                    else:
                        med = v / 4.345 if 'week' in unit else v / 30.44 if 'day' in unit else v
                    gtype = a.get('type', '')
                    rows.append(dict(nct=nct, recurrent=recurrent, phase=phase, group=gt, arm_type=gtype,
                                     interventions='|'.join(a.get('interventionNames', [])),
                                     control=bool(CTL.search(gtype)) or bool(re.search(r'\bcontrol|placebo|standard of care|lomustine alone|lomustine monotherapy|\bccnu alone', gt, re.I)),
                                     n=n, kind=kind, pfs6_percent=pfs6, median_pfs_months=med, value_raw=v, unit_raw=unit, gbm_only=gbm_only,
                                     outcome_title=om.get('title', '')[:200]))
D = pd.DataFrame(rows)
D.to_csv('ctgov_arms.csv', index=False)
log = dict(studies_with_results=len(studies), studies_with_pfs_outcome=int(D.nct.nunique()) if len(D) else 0, rows=len(D),
           recurrent_control_rows_pfs6=int(((D.kind == 'pfs6') & D.recurrent & D.control).sum()) if len(D) else 0,
           recurrent_control_rows_median=int(((D.kind == 'median') & D.recurrent & D.control).sum()) if len(D) else 0)
json.dump(log, open('ctgov_log.json', 'w'), indent=1)
print(log)
