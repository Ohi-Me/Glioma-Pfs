"""Revision R2, step 3 (CPU): assemble the documents for model-assisted extraction.
Documents: every likely single-arm phase II report (phase2_links.csv) and every randomised report linked to one of their
agents (rand_pmids). Full text is taken from PubMed Central when the article body is available (open access);
otherwise the PubMed abstract is used. Reference lists are removed; text is capped at 60,000 characters.
Writes docs.jsonl (one JSON object per line) and fetch_log.json."""
import json
import re
import time

import pandas as pd
import requests

L = pd.read_csv('phase2_links.csv', dtype={'pmid': str})
P2 = pd.read_csv('phase2_candidates.csv', dtype={'pmid': str}).drop_duplicates('pmid').set_index('pmid')
P3 = pd.read_csv('phase3_pubmed.csv', dtype={'pmid': str}).drop_duplicates('pmid').set_index('pmid')
rand = sorted({p for s in L.rand_pmids.dropna().astype(str) for p in s.split('|') if p and p != 'nan'})
items = [('phase2', p, P2.loc[p]) for p in L.pmid] + [('rand', p, P3.loc[p]) for p in rand if p in P3.index]
print('documents', len(items), 'phase2', len(L), 'rand', len(rand), flush=True)


def get(url, params, tries=5):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90, headers={'User-Agent': 'research-client'})
            if r.status_code == 200:
                return r
        except Exception:
            pass
        time.sleep(3 * (k + 1))
    return None


pm2pmc = {}
ids = [p for _, p, _ in items]
for i in range(0, len(ids), 100):
    r = get('https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/', dict(ids=','.join(ids[i:i + 100]), format='json', tool='research-client'))
    if r:
        for x in r.json().get('records', []):
            if x.get('pmcid'):
                pm2pmc[str(x.get('pmid'))] = x['pmcid']
    time.sleep(.4)


def clean(xml):
    xml = re.sub(r'<ref-list.*?</ref-list>', ' ', xml, flags=re.S)
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', xml)).strip()


n_full = 0
with open('docs.jsonl', 'w', encoding='utf-8') as f:
    for kind, p, row in items:
        title, abstract, year = str(row.get('title', '')), str(row.get('abstract', '')), str(row.get('year', ''))
        text, src, pmc = f'TITLE: {title}\nABSTRACT: {abstract}', 'abstract', pm2pmc.get(p, '')
        if pmc:
            r = get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi', dict(db='pmc', id=pmc[3:], retmode='xml'))
            time.sleep(.4)
            if r is not None and '<body' in r.text:
                body = clean(r.text.split('<body', 1)[1])
                text, src = f'TITLE: {title}\nABSTRACT: {abstract}\nFULL TEXT: {body}'[:60000], 'pmc_fulltext'
                n_full += 1
        f.write(json.dumps(dict(doc_id=f'{"p2" if kind == "phase2" else "r"}_{p}', kind=kind, pmid=p, pmcid=pmc, year=year,
                                title=title, text_source=src, text=text), ensure_ascii=False) + '\n')
json.dump(dict(documents=len(items), phase2=len(L), rand=len(rand), with_pmcid=len(pm2pmc), fulltext=n_full), open('fetch_log.json', 'w'), indent=1)
print(open('fetch_log.json').read())
print('ALL DONE')
