"""ClinicalTrials.gov screen: glioma/meningioma studies with results that post two or more PFS outcome measures
differing by reader (investigator/local vs central/independent) or criteria (RANO, Macdonald, mRANO, iRANO, volumetric).
Prints each candidate study with every PFS measure (title, timeframe, unit, per-group values) for hand pairing."""
import json
import re
import time
import urllib.parse
import urllib.request

API = 'https://clinicaltrials.gov/api/v2/studies'
TAG = re.compile(r'investigator|local|site|central|independent|IRF|IRC|BICR|BIRC|RANO|Macdonald|mRANO|iRANO|volumetric|RECIST|blinded', re.I)


def get(u):
    err = None
    for k in range(5):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'research-client'}), timeout=90).read())
        except Exception as e:
            err = e
            time.sleep(10 * (k + 1))
    print('FAIL', u[:120], err, flush=True)
    return None


studies = []
for cond in ('glioblastoma', 'glioma', 'meningioma', 'gliosarcoma'):
    tok = None
    while True:
        q = {'query.cond': cond, 'aggFilters': 'results:with', 'pageSize': 200, 'fields': 'NCTId,BriefTitle,OutcomeMeasuresModule'}
        if tok:
            q['pageToken'] = tok
        j = get(API + '?' + urllib.parse.urlencode(q))
        if not j:
            break
        studies += j.get('studies', [])
        tok = j.get('nextPageToken')
        if not tok:
            break
    print(cond, 'cum studies', len(studies), flush=True)

seen, hits = set(), 0
for s in studies:
    ps = s.get('protocolSection', {})
    nct = ps.get('identificationModule', {}).get('nctId')
    if nct in seen:
        continue
    seen.add(nct)
    oms = s.get('resultsSection', {}).get('outcomeMeasuresModule', {}).get('outcomeMeasures', [])
    pfs = [o for o in oms if re.search(r'progression[- ]free|PFS', o.get('title', '') + o.get('description', ''), re.I)]
    tags = {m.group(0).lower() for o in pfs for m in TAG.finditer(o.get('title', '') + ' ' + o.get('description', '')[:400])}
    if len(pfs) < 2 or len(tags) < 2:
        continue
    hits += 1
    print('=====', nct, ps.get('identificationModule', {}).get('briefTitle', '')[:150], '| tags:', ' '.join(sorted(tags)), flush=True)
    for o in pfs:
        print('  -', o.get('type'), '|', o.get('title', '')[:200], '|', o.get('timeFrame', '')[:80], '|', o.get('unitOfMeasure', ''), '|', o.get('paramType', ''))
        print('     desc:', re.sub(r'\s+', ' ', o.get('description', ''))[:300])
        gid = {g['id']: g.get('title', '')[:50] for g in o.get('groups', [])}
        for c in o.get('classes', [])[:3]:
            for cat in c.get('categories', [])[:3]:
                for m in cat.get('measurements', []):
                    print('     ', c.get('title', '')[:40], cat.get('title', '')[:30], gid.get(m.get('groupId'), m.get('groupId')), m.get('value'), m.get('lowerLimit', ''), m.get('upperLimit', ''))
        for d in o.get('denoms', [])[:1]:
            print('      denoms', [(gid.get(c.get('groupId')), c.get('value')) for c in d.get('counts', [])])
print('studies', len(seen), 'candidates', hits)
print('ALL DONE')
