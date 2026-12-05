"""Source verification of the extracted values used in the analyses.
Checks, against the stored source text (docs.jsonl):
 1. Included phase II trials (p23_trials.csv, inc=True): the PFS6 quotation occurs in the source; the PFS6 value occurs in the
    quotation (or, if derived, in the source); the enrolled number occurs in the source.
 2. Randomized arms used in arm pairs (arms_pairs.csv) and literature control arms (arms_controls.csv): the arms quotation occurs in
    the source, and each used PFS6 / median PFS value occurs in the source.
 3. Randomized reports in recurrent disease linked to go drugs (linkage_table.csv): the primary-result quotation occurs in the source,
    and the linked drug name occurs in the source (title, abstract or text).
 4. Table 3 trials: extracted fields and every source sentence about PFS, MRI schedule, criteria, confirmation and review, for reading.
Writes verify_report.json, verify_flags.csv, table3_evidence.txt."""
import difflib
import json
import re

import pandas as pd

norm = lambda s: re.sub(r'\s+', ' ', str(s).lower().replace(' ', ' ').replace(' ', ' ').replace('−', '-').replace('–', '-')).strip()
DOCS = {}
for fn in ('docs.jsonl',):
    for line in open(fn, encoding='utf-8'):
        d = json.loads(line)
        DOCS.setdefault(str(d['pmid']), []).append(norm(d.get('title', '')) + ' ' + norm(d.get('text', '')))
txt = lambda pmid: ' '.join(DOCS.get(str(pmid), []))


def quote_in(q, t):
    q, t = norm(q), t
    if not q or q in ('none', 'nan', 'null'):
        return None
    if q in t:
        return 1.0
    sm = difflib.SequenceMatcher(None, t, q, autojunk=False)
    m = sm.find_longest_match(0, len(t), 0, len(q))
    return round(m.size / len(q), 2)


def num_forms(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return []
    if v != v:
        return []
    f = {f'{v:g}', f'{v:.1f}', f'{v:.2f}'}
    if v == int(v):
        f.add(str(int(v)))
    return sorted(f)


def num_in(v, t):
    forms = num_forms(v)
    if not forms:
        return None
    return any(re.search(r'(?<![\d.])' + re.escape(x) + r'(?![\d])', t) for x in forms)


flags, rep = [], {}
# 1. phase II
T = pd.read_csv('p23_trials.csv', dtype={'pmid': str})
T = T[T['inc'].astype(str) == 'True']
c = dict(trials=len(T), source_found=0, quote_exact=0, quote_close=0, pfs6_in_quote=0, pfs6_in_source=0, n_in_source=0)
for _, r in T.iterrows():
    t = txt(r.pmid)
    if not t:
        flags.append(dict(part='phase2', pmid=r.pmid, issue='no source text')); continue
    c['source_found'] += 1
    qi = quote_in(r.quote_pfs6, t)
    c['quote_exact'] += qi == 1.0
    c['quote_close'] += (qi or 0) >= 0.9
    iq = num_in(r.pfs6, norm(r.quote_pfs6)); isrc = num_in(r.pfs6, t)
    c['pfs6_in_quote'] += bool(iq); c['pfs6_in_source'] += bool(isrc)
    c['n_in_source'] += bool(num_in(r.n_enrolled, t))
    if (qi or 0) < 0.9 or not isrc:
        flags.append(dict(part='phase2', pmid=r.pmid, issue=f'quote match {qi}; pfs6 {r.pfs6} in quote {iq}, in source {isrc}', quote=r.quote_pfs6))
rep['phase2'] = c

# 2. randomized arms (pairs and literature controls)
AF = {}
for line in open('arms_final.jsonl', encoding='utf-8'):
    j = json.loads(line); AF[str(j['pmid'])] = j['final'] or {}
P = pd.read_csv('arms_pairs.csv', dtype={'p2_pmid': str, 'r_pmid': str})
P = P[(P.p2_pfs6 > 0) & (P.r_pfs6 > 0)]
Cc = pd.read_csv('arms_controls.csv', dtype={'pmid': str})
c = dict(pair_arms=len(P), control_arms=len(Cc), quote_ok=0, value_in_source=0, values=0)
seen = set()
for kind, pm, vals in [('pair', r.r_pmid, [r.r_pfs6]) for _, r in P.iterrows()] + \
                      [('control', r.pmid, [r.pfs6_rep, r.median_pfs]) for _, r in Cc.iterrows()]:
    t = txt(pm)
    if not t:
        flags.append(dict(part=kind, pmid=pm, issue='no source text')); continue
    if pm not in seen:
        seen.add(pm)
        qi = quote_in(AF.get(pm, {}).get('quote_arms'), t)
        c['quote_ok'] += (qi or 0) >= 0.9
        if qi is not None and qi < 0.9:
            flags.append(dict(part=kind, pmid=pm, issue=f'arms quote match {qi}', quote=AF.get(pm, {}).get('quote_arms')))
    for v in vals:
        if pd.notna(v):
            c['values'] += 1
            ok = num_in(v, t)
            c['value_in_source'] += bool(ok)
            if not ok:
                flags.append(dict(part=kind, pmid=pm, issue=f'value {v} not found in source text'))
rep['arms'] = c

# 3. linkage
L = pd.read_csv('linkage_table.csv', dtype={'randomised PMID': str})
L = L[L['setting'].astype(str).str.lower() == 'recurrent']
c = dict(rows=len(L), drugs=L['drug'].nunique(), reports=L['randomised PMID'].nunique(), quote_ok=0, drug_in_source=0)
lk = []
for _, r in L.iterrows():
    t = txt(r['randomised PMID'])
    qi = quote_in(r['supporting quotation'], t) if t else None
    din = r['drug'].lower() in t if t else None
    c['quote_ok'] += (qi or 0) >= 0.9; c['drug_in_source'] += bool(din)
    lk.append(dict(drug=r['drug'], pmid=r['randomised PMID'], endpoint=r['primary endpoint'], met=r['met (extracted)'],
                   credited=r['success credited to drug'], quote_match=qi, drug_in_source=din, quote=r['supporting quotation'], title=r['title']))
    if (qi or 0) < 0.9 or not din:
        flags.append(dict(part='linkage', pmid=r['randomised PMID'], issue=f"drug {r['drug']} in source {din}; quote match {qi}", quote=r['supporting quotation']))
rep['linkage'] = c
rep['linkage_rows'] = lk

# 4. Table 3 evidence
PM = ['42810412', '40808295', '37515669', '34728525', '34729484', '31755915', '33067319', '33235994']
KEY = re.compile(r'progression-free|pfs|mri|magnetic resonance|rano|macdonald|confirm|central|independent|investigator|every \d|weeks|enrol|enroll|patients were|evaluable', re.I)
with open('table3_evidence.txt', 'w', encoding='utf-8') as fh:
    for pm in PM:
        r = T[T.pmid == pm]
        fh.write(f'\n######## PMID {pm}\n')
        if len(r):
            r = r.iloc[0]
            for k in ('investigational', 'backbone', 'population', 'n_enrolled', 'n_glioblastoma', 'pfs6', 'pfs6_ci', 'mri_interval_weeks', 'response_criteria',
                      'confirmation_required', 'reader', 'year', 'text_source', 'quote_pfs6', 'quote_schedule'):
                fh.write(f'{k}: {r.get(k)}\n')
        for line in open('docs.jsonl', encoding='utf-8'):
            d = json.loads(line)
            if str(d['pmid']) == pm:
                fh.write(f"TITLE: {d.get('title')}\n")
                for s in re.split(r'(?<=[.;])\s+', d.get('text', '')):
                    if KEY.search(s) and len(s) < 900:
                        fh.write('  > ' + s.strip() + '\n')
                break
pd.DataFrame(flags).to_csv('verify_flags.csv', index=False)
json.dump(rep, open('verify_report.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in rep.items() if k != 'linkage_rows'}, indent=1, default=str))
print('flags', len(flags))
