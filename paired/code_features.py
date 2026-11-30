"""Extract measurement-procedure sentences (MRI schedule, missed assessments, criteria, confirmation, progression date, reader)
from the full text of each glioblastoma source report and the historical benchmark papers, for manual coding."""
import csv, json, re, time, urllib.parse, urllib.request
API = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'
def get(u, js=False):
    for k in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'research-client'}), timeout=90).read()
            return json.loads(b) if js else b.decode('utf-8', 'replace')
        except Exception:
            time.sleep(15 * (k + 1))
arms = list(csv.DictReader(open('../real_curves/arms.csv')))
ids = sorted({a['fig'].split('__')[0] for a in arms if a['group'] == 'rGBM'})
for doi in ('10.1215/15228517-2007-062', '10.1215/15228517-2006-025'):
    r = get(API + 'search?' + urllib.parse.urlencode(dict(query=f'DOI:"{doi}"', format='json')), True)
    for h in (r or {}).get('resultList', {}).get('result', []):
        print('benchmark', doi, h.get('pmcid'), h.get('title'))
        if h.get('pmcid'):
            ids.append(h['pmcid'])
PAT = {'schedule': r'(MRI|magnetic resonance|imaging|scan|radiolog|tumou?r (assessment|evaluation)|response (assessment|evaluation)).{0,80}(every|each|q ?\d|week|cycle|month)|(every|each) \w+ (weeks|cycles|months).{0,60}(MRI|imaging|scan)',
       'missed': r'missed|missing (scan|MRI|assessment)|delayed (scan|assessment)|window',
       'criteria': r'\bRANO\b|Macdonald|mRANO|iRANO|RECIST|Levin|response criteria',
       'confirm': r'confirm',
       'date': r'date of (first )?(progression|documented)|progression date|back-?dat',
       'reader': r'central (review|reader|radiolog)|independent (review|radiolog|central)|investigator[- ]assessed|local (review|investigator|radiolog)|blinded'}
import os
done = set(re.findall(r'^===== (PMC[0-9]+)', open('logs/code_features.log').read(), re.M)) if os.environ.get('RESUME') == '1' and os.path.exists('logs/code_features.log') else set()
for pid in [i for i in ids if i not in done]:
    x = get(API + pid + '/fullTextXML') or ''
    t = re.search(r'<article-title>(.*?)</article-title>', x, re.S)
    print('=====', pid, re.sub(r'<[^>]+>', '', t.group(1))[:150] if t else 'NO FULL TEXT', flush=True)
    x = re.sub(r'<ref-list.*?</ref-list>', ' ', x, flags=re.S)
    sents = []
    for m in re.finditer(r'<(p|tr|caption)[ >].*?</\1>', x, flags=re.S):
        s = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', m.group(0))).strip()
        sents += re.split(r'(?<=[.;])\s+(?=[A-Z(])', s) if m.group(1) == 'p' else [s]
    for k, p in PAT.items():
        hit = [s for s in sents if re.search(p, s, re.I) and len(s) < 600][:4]
        for s in hit:
            print(f'  [{k}]', s)
print('ALL DONE')
