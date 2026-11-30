"""Revision R4, item 2a (CPU): more full texts for the reporting audit. For phase II documents that so far have only the PubMed
abstract, look the PMID up in Europe PMC and take the open full-text XML when it exists (reference list removed, 60,000-character cap).
Writes ft2/docs.jsonl (same doc_id, text_source 'epmc_fulltext'), ft2/fetch_more_log.json."""
import json
import os
import re
import time

import requests

EP = 'https://www.ebi.ac.uk/europepmc/webservices/rest'
os.makedirs('ft2', exist_ok=True)


def get(url, params=None, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90, headers={'User-Agent': 'research-client'})
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    return None


def clean(xml):
    xml = re.sub(r'<ref-list.*?</ref-list>', ' ', xml, flags=re.S)
    xml = re.sub(r'<(table-wrap-foot|fn-group|ack)\b.*?</\1>', ' ', xml, flags=re.S)
    body = re.search(r'<body.*?</body>', xml, flags=re.S)
    abstract = re.search(r'<abstract.*?</abstract>', xml, flags=re.S)
    txt = (abstract.group(0) if abstract else '') + ' ' + (body.group(0) if body else '')
    txt = re.sub(r'<(/?)(td|th)[^>]*>', ' | ', txt)
    txt = re.sub(r'</(p|title|tr|sec)>', '\n', txt)
    txt = re.sub(r'<[^>]+>', ' ', txt)
    txt = re.sub(r'[ \t]+', ' ', txt)
    txt = re.sub(r'\n\s*\n+', '\n', txt)
    return txt.strip()[:60000], bool(body)


docs = [d for d in map(json.loads, open('docs.jsonl', encoding='utf-8')) if d['kind'] == 'phase2' and d['text_source'] != 'pmc_fulltext']
log = dict(candidates=len(docs), with_pmcid=0, fulltext=0, no_body=0)
with open('ft2/docs.jsonl', 'w', encoding='utf-8') as f:
    for d in docs:
        r = get(f'{EP}/search', dict(query=f'EXT_ID:{d["pmid"]} AND SRC:MED', resultType='core', format='json'))
        res = (r.json().get('resultList', {}).get('result') or [{}])[0] if r is not None else {}
        pmc = res.get('pmcid')
        if not pmc:
            continue
        log['with_pmcid'] += 1
        x = get(f'{EP}/{pmc}/fullTextXML')
        if x is None:
            continue
        txt, has_body = clean(x.text)
        if not has_body or len(txt) < 3000:
            log['no_body'] += 1
            continue
        log['fulltext'] += 1
        f.write(json.dumps(dict(d, text=txt, text_source='epmc_fulltext', pmcid=pmc), ensure_ascii=False) + '\n')
        time.sleep(0.2)
json.dump(log, open('ft2/fetch_more_log.json', 'w'), indent=1)
print(log)
