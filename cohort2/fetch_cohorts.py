"""Revision R3, step 3 (CPU, server): fetch the small clinical/RANO tables (no images) of two public CC BY 4.0 TCIA collections
and write an inventory of their columns, so the second patient-level cohort analysis can be designed.
  MU-Glioma-Post (DOI 10.7937/7K9K-3C83): 203 patients, up to 6 post-treatment MRI timepoints, progression/recurrence dates.
  CFB-GBM (DOI 10.7937/v9pn-2f72): 264 patients, t0/t1/t2 MRI, volumetric RANO 2.0 categories, overall survival.
Only .xlsx/.xls/.csv/.tsv links on the collection pages are downloaded (no image packages). Writes raw/<collection>/*, inventory.json."""
import json
import os
import re
import urllib.parse
import urllib.request

PAGES = {'MU-Glioma-Post': 'https://www.cancerimagingarchive.net/collection/mu-glioma-post/',
         'CFB-GBM': 'https://www.cancerimagingarchive.net/collection/cfb-gbm/'}
UA = {'User-Agent': 'Mozilla/5.0 (research data download)'}
MAX_BYTES = 50 * 1024 * 1024


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read(MAX_BYTES + 1)


inv = {}
for name, page in PAGES.items():
    os.makedirs(f'raw/{name}', exist_ok=True)
    html = get(page).decode('utf-8', 'replace')
    links = sorted({urllib.parse.urljoin(page, h) for h in re.findall(r'href=["\']([^"\']+)["\']', html)
                    if re.search(r'\.(xlsx|xls|csv|tsv)(\?|$)', h, re.I)})
    inv[name] = dict(page=page, links=links, files={})
    for u in links:
        fn = f'raw/{name}/' + re.sub(r'[^A-Za-z0-9._-]', '_', urllib.parse.unquote(u.split('/')[-1].split('?')[0]))
        try:
            b = get(u)
            if len(b) > MAX_BYTES:
                inv[name]['files'][fn] = 'skipped: larger than 50 MB'
                continue
            open(fn, 'wb').write(b)
            info = dict(bytes=len(b))
            try:
                import pandas as pd
                if fn.lower().endswith(('.xlsx', '.xls')):
                    sheets = pd.read_excel(fn, sheet_name=None)
                else:
                    sheets = {'table': pd.read_csv(fn, sep='\t' if fn.lower().endswith('.tsv') else ',')}
                info['sheets'] = {s: dict(rows=len(d), columns=[str(c) for c in d.columns][:120],
                                          example=d.head(2).astype(str).to_dict('records')) for s, d in sheets.items()}
            except Exception as e:
                info['read_error'] = repr(e)[:300]
            inv[name]['files'][fn] = info
        except Exception as e:
            inv[name]['files'][fn] = f'download error: {e!r}'[:300]
    print(name, len(links), 'table links', flush=True)
json.dump(inv, open('inventory.json', 'w'), indent=1, default=str)
print(json.dumps({k: dict(links=v['links'], files={f: (x if isinstance(x, str) else {s: (y['rows'], y['columns'][:40]) for s, y in x.get('sheets', {}).items()} or x)
                                                for f, x in v['files'].items()}) for k, v in inv.items()}, indent=1, default=str))
print('ALL DONE')
