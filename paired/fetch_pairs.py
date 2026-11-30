"""Europe PMC full-text screen: open-access glioma/meningioma papers that report PFS under two or more criteria or readers,
pull full text from Europe PMC, and keep only sentences/table rows that name PFS together with a criterion or reader.
Output: hits_old.csv (one row per paper) and snippets.jsonl (candidate sentences). Numbers were extracted by hand afterwards;
the screened lists are hits_screened_pre2023.csv and hits_screened_2023on.csv."""
import csv
import json
import re
import time
import urllib.parse
import urllib.request

API = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'
Q = [
    '(glioblastoma OR glioma) AND ("mRANO" OR "iRANO" OR "modified RANO" OR "RANO 2.0") AND ("progression-free" OR PFS)',
    '(glioblastoma OR glioma) AND "Macdonald" AND "RANO" AND ("progression-free survival" OR PFS) AND (compar* OR versus)',
    '(glioblastoma OR glioma) AND ("central review" OR "independent review" OR "blinded independent" OR "central radiology" OR BICR OR "independent radiology") AND ("progression-free" OR PFS)',
    '(glioblastoma OR glioma) AND ("local review" OR "investigator-assessed" OR "investigator assessed" OR "site-assessed") AND ("progression-free" OR PFS)',
    'meningioma AND ("central review" OR "RANO" OR "Macdonald") AND ("progression-free survival" OR PFS6) AND (criteria OR reader)',
    '(glioblastoma OR glioma) AND ("pseudoprogression" AND "confirmation") AND ("progression-free survival") AND (criteria OR RANO)',
]
CRIT = re.compile(r'\b(m?RANO|iRANO|RANO[- ]?2\.0|RANO-HGG|Macdonald|RECIST|Levin|volumetric|central(ly)?|local(ly)?|investigator|independent|BICR|IRF|site[- ]?(assessed|read)|reader)\b', re.I)
PFS = re.compile(r'(PFS|progression[- ]free)', re.I)
NUM = re.compile(r'\d+(\.\d+)?\s*(%|months?|weeks?|mo\b)')


def get(url, tries=4):
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-client'}), timeout=60) as r:
                return r.read().decode('utf-8', 'replace')
        except Exception as e:
            time.sleep(3 * (k + 1))
            err = e
    print('FAIL', url[:120], err, flush=True)
    return None


papers = {}
for qi, q in enumerate(Q):
    cursor = '*'
    for _ in range(4):
        u = API + 'search?' + urllib.parse.urlencode(dict(query=q + ' AND OPEN_ACCESS:Y AND HAS_FT:Y', format='json', pageSize=250,
                                                           resultType='lite', cursorMark=cursor))
        t = get(u)
        if not t:
            break
        j = json.loads(t)
        res = j.get('resultList', {}).get('result', [])
        for r in res:
            if r.get('pmcid'):
                papers.setdefault(r['pmcid'], dict(pmcid=r['pmcid'], pmid=r.get('pmid', ''), title=r.get('title', ''),
                                                   journal=r.get('journalTitle', ''), year=r.get('pubYear', ''), queries=set()))['queries'].add(qi)
        nc = j.get('nextCursorMark')
        if not nc or nc == cursor or len(res) < 250:
            break
        cursor = nc
    print('query', qi, 'cum papers', len(papers), flush=True)


def text_units(xml):
    xml = re.sub(r'<ref-list.*?</ref-list>', ' ', xml, flags=re.S)
    units = []
    for m in re.finditer(r'<(p|tr|caption|title)[ >].*?</\1>', xml, flags=re.S):
        s = re.sub(r'<[^>]+>', ' ', m.group(0))
        s = re.sub(r'\s+', ' ', s).strip()
        if m.group(1) == 'p':
            units += re.split(r'(?<=[.;])\s+(?=[A-Z(])', s)
        else:
            units.append('[' + m.group(1) + '] ' + s)
    return units


import os
from concurrent.futures import ThreadPoolExecutor
ONLY_NEW = os.environ.get("ONLY_NEW") == "1"
RESUME = os.path.exists("snippets.jsonl") and not ONLY_NEW
todo = sorted((k, v) for k, v in papers.items() if (re.match(r"PMC1[0-2][0-9]{6}$", k) if ONLY_NEW else not (RESUME and re.match(r"PMC1[0-2][0-9]{6}$", k))))
SNIP = "snippets_pmc1x.jsonl" if ONLY_NEW else "snippets.jsonl"
HITS = "hits_pmc1x.csv" if ONLY_NEW else "hits_old.csv"
print("todo", len(todo), flush=True)
with ThreadPoolExecutor(8) as ex:
    XML = ex.map(lambda kv: get(API + kv[0] + "/fullTextXML"), todo)
rows = []
with open(SNIP, "w" if ONLY_NEW else "a") as fo:
    for i, ((pid, p), x) in enumerate(zip(todo, XML)):
        if not x:
            continue
        sn = [u for u in text_units(x) if PFS.search(u) and CRIT.search(u) and NUM.search(u) and len(u) < 1500]
        crits = sorted({m.group(0).lower() for u in sn for m in CRIT.finditer(u)})
        rows.append(dict(p, queries=' '.join(map(str, sorted(p['queries']))), n_snippets=len(sn), crit_terms=' '.join(crits)[:200]))
        for u in sn:
            fo.write(json.dumps(dict(pmcid=pid, text=u)) + '\n')
        if i % 25 == 0:
            print(i, pid, len(sn), flush=True)
with open(HITS, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: -r['n_snippets']))
print('papers', len(rows), 'with snippets', sum(r['n_snippets'] > 0 for r in rows))
print('ALL DONE')
