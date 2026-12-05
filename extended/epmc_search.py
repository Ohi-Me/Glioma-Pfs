"""Second database (Europe PMC, including full-text search) for the phase II and randomised-trial searches.
Records already retrieved from PubMed are removed by PMID; the remaining records become documents (open full text when available,
otherwise the abstract) in the same format as phase23/docs.jsonl, for screening and extraction with the same pipeline.
Writes epmc/docs.jsonl, epmc_records.csv, epmc_log.json"""
import datetime
import html
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

API = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'
H = {'User-Agent': 'research-client'}
GLI = 'TITLE_ABS:("glioblastoma" OR "high-grade glioma" OR "malignant glioma" OR "gliosarcoma")'
Q2 = (f'{GLI} AND TITLE_ABS:(recurrent OR recurrence OR progressive OR relapsed OR refractory) '
      'AND TITLE_ABS:("phase II" OR "phase 2" OR "phase IIa" OR "phase IIb") '
      'AND ("progression-free" OR PFS) '
      'AND ("6-month" OR "six-month" OR "6 months" OR "six months" OR PFS6 OR "PFS-6" OR "PFS 6") '
      'NOT PUB_TYPE:"review" NOT PUB_TYPE:"systematic-review" NOT SRC:PPR')
Q3 = ('TITLE_ABS:("glioblastoma" OR "high-grade glioma" OR "malignant glioma") '
      'AND (TITLE_ABS:("phase III" OR "phase 3") OR (TITLE_ABS:("phase II" OR "phase 2") AND PUB_TYPE:"Randomized Controlled Trial")) '
      'AND TITLE_ABS:(randomized OR randomised OR randomly) '
      'NOT PUB_TYPE:"review" NOT TITLE:(protocol OR "secondary analysis" OR "post hoc") NOT SRC:PPR')


def get(url, params=None, tries=2, js=True):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=H, timeout=(10, 25))
            if r.status_code == 200:
                return r.json() if js else r.text
            if r.status_code == 404:
                return None
        except Exception as e:  # noqa: BLE001
            print('retry', k, e, flush=True)
        time.sleep(2 + 3 * k)
    return None


def search(q):
    out, cur, hits = [], '*', None
    while True:
        j = get(API + 'search', dict(query=q, format='json', pageSize=1000, cursorMark=cur, resultType='core'))
        if not j:
            break
        hits = j.get('hitCount', hits)
        res = j.get('resultList', {}).get('result', [])
        out += res
        nxt = j.get('nextCursorMark')
        if not res or not nxt or nxt == cur:
            break
        cur = nxt
    return out, hits


def clean(xml):
    k = xml.find('<ref-list')
    if k > 0:
        xml = xml[:k]
    xml = re.sub(r'<[^>]+>', ' ', xml)
    return re.sub(r'\s+', ' ', html.unescape(xml)).strip()


old = set()
for fn in ('../phase23/phase2_candidates.csv', '../phase23/phase3_pubmed.csv'):
    old |= set(pd.read_csv(fn, usecols=['pmid'])['pmid'].astype(str))
log = dict(run_date=datetime.date.today().isoformat(), pubmed_records_before=len(old), queries={})
rows, docs = [], []
os.makedirs('epmc', exist_ok=True)
for kind, q in (('phase2', Q2), ('rand', Q3)):
    res, hits = search(q)
    new = [r for r in res if str(r.get('pmid', '')) not in old]
    log['queries'][kind] = dict(query=q, hits=hits, retrieved=len(res), already_in_pubmed_set=len(res) - len(new), new=len(new))
    print(kind, log['queries'][kind], flush=True)
    T_END = time.time() + 240

    def ft(r):
        if time.time() > T_END:
            return None
        pc = r.get('pmcid', '') or ''
        if pc and (r.get('isOpenAccess') == 'Y' or r.get('inEPMC') == 'Y'):
            x = get(API + f'{pc}/fullTextXML', js=False)
            return clean(x) if x else None
        return None
    with ThreadPoolExecutor(8) as pool_:
        FT = list(pool_.map(ft, new))
    print(kind, 'full texts', sum(x is not None for x in FT), flush=True)
    for r, body in zip(new, FT):
        pmid, pmcid = str(r.get('pmid', '') or ''), r.get('pmcid', '') or ''
        title = r.get('title', '') or ''
        ab = clean(r.get('abstractText', '') or '')
        text, src = f'TITLE: {title}\nABSTRACT: {ab}', 'abstract'
        if body:
            text, src = f'TITLE: {title}\nABSTRACT: {ab}\nFULL TEXT: {body}'[:60000], 'epmc_fulltext'
        if len(ab) < 50 and src == 'abstract':
            continue  # nothing to read
        rid = pmid or r.get('id', '')
        rows.append(dict(kind=kind, id=rid, pmid=pmid, pmcid=pmcid, source=r.get('source'), year=r.get('pubYear'), journal=r.get('journalTitle'),
                         title=title, text_source=src, pub_types='|'.join(r.get('pubTypeList', {}).get('pubType', []))))
        docs.append(dict(doc_id=f'{"e2" if kind == "phase2" else "er"}_{rid}', kind=kind, pmid=rid, pmcid=pmcid, year=r.get('pubYear'),
                         title=title, text_source=src, text=text))
seen, uniq = set(), []
for d in docs:
    if d['doc_id'] not in seen:
        seen.add(d['doc_id']); uniq.append(d)
with open('epmc/docs.jsonl', 'w', encoding='utf-8') as f:
    for d in uniq:
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
pd.DataFrame(rows).drop_duplicates(['kind', 'id']).to_csv('epmc_records.csv', index=False)
log['documents_written'] = len(uniq)
log['documents_fulltext'] = sum(d['text_source'] == 'epmc_fulltext' for d in uniq)
log['by_kind'] = pd.Series([d['kind'] for d in uniq]).value_counts().to_dict() if uniq else {}
json.dump(log, open('epmc_log.json', 'w'), indent=1)
print(json.dumps(log, indent=1), flush=True)
