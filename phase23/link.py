"""Revision R2, step 2: automatic pre-linkage of phase II agents to later randomised trials (for human checking).
Reads phase2_candidates.csv, phase3_pubmed.csv and ctgov_phase3.csv (from search.py); no network.
For each likely single-arm phase II report: extract the investigational agents (drug dictionary + drug-name suffixes + code
names such as ABT-414), separate standard backbones (temozolomide, bevacizumab, lomustine, ...), and find randomised
reports (PubMed, published in or after the phase II year) and registered phase 3 trials (ClinicalTrials.gov) of the same
agent. Phase III outcome is only a keyword hint from the abstract and must be confirmed by reading the paper.
Writes phase2_links.csv (one row per phase II report), agent_summary.csv (one row per agent), link_log.json."""
import json
import re

import pandas as pd

P2 = pd.read_csv('phase2_candidates.csv', dtype={'pmid': str})
P3 = pd.read_csv('phase3_pubmed.csv', dtype={'pmid': str})
CT = pd.read_csv('ctgov_phase3.csv')
P2 = P2[P2.likely_single_arm_phase2].copy()

BACKBONE = {'temozolomide', 'bevacizumab', 'lomustine', 'carmustine', 'radiotherapy', 'radiation', 'irinotecan', 'procarbazine', 'vincristine'}
KNOWN = """temozolomide bevacizumab lomustine carmustine procarbazine vincristine irinotecan etoposide carboplatin cisplatin
tamoxifen thalidomide lenalidomide celecoxib chloroquine isotretinoin valganciclovir metformin disulfiram dordaviprone marizomib
regorafenib depatuxizumab rindopepimut enzastaurin cilengitide trebananib aflibercept cediranib nivolumab pembrolizumab durvalumab
ipilimumab atezolizumab avelumab ofranergene vocimagene eflornithine mibefradil veliparib olaparib niraparib abemaciclib palbociclib
afatinib dacomitinib erlotinib gefitinib lapatinib imatinib sunitinib sorafenib pazopanib vandetanib cabozantinib axitinib tipifarnib
everolimus temsirolimus sirolimus bortezomib vorinostat panobinostat plerixafor galunisertib trabedersen onartuzumab rilotumumab
ficlatuzumab buparlisib selinexor paxalisib berubicin fotemustine nimotuzumab cetuximab panitumumab dasatinib nintedanib
tivozanib anlotinib apatinib vorasidenib ivosidenib dabrafenib trametinib vemurafenib binimetinib encorafenib larotrectinib entrectinib
crizotinib ceritinib alectinib capecitabine gemcitabine paclitaxel docetaxel cabazitaxel pemetrexed methotrexate hydroxyurea
interferon interleukin dendritic tumor-treating optune novottf ttfields oncolytic poliovirus reovirus parvovirus temferon
bafetinib tesevatinib ponatinib sapanisertib onc201 vb-111 toca rhenium lutetium boron bnct"""
KNOWN = set(KNOWN.split())
SUFFIX = re.compile(r'\b[a-z]{3,}(?:mab|nib|lib|parib|stat|platin|taxel|mustine|rubicin|tecan|zomib|limus|lisib|degib|ciclib|cept|leucel|vec|tide|stine|zole)\b')
CODE = re.compile(r'\b[A-Z]{2,5}-?\d{2,6}[A-Z]?\b')
NOT_DRUG = {'cytostat', 'neutrophil', 'peptide', 'nucleotide', 'statistic', 'cxcl12', 'cd68', 'gbm13'}
ALIAS = {'cpt11': 'irinotecan', 'sn38': 'irinotecan', 'vp16': 'etoposide', 'abt414': 'depatuxizumab', 'tki258': 'dovitinib',
         'mk3475': 'pembrolizumab', 'bms936558': 'nivolumab', 'vb111': 'ofranergene', 'onc201': 'dordaviprone', 'bcnu': 'carmustine', 'ccnu': 'lomustine',
         'tmz': 'temozolomide', 'amg386': 'trebananib', 'nci': None, 'rtog': None}


def agents(text):
    t = str(text)
    low = t.lower()
    a = {w for w in re.findall(r'[a-z][a-z0-9\-]+', low) if w in KNOWN}
    a |= {m.group(0) for m in SUFFIX.finditer(low)} - NOT_DRUG
    a |= {m.group(0).lower().replace('-', '') for m in CODE.finditer(t) if not re.match(r'(?:NCT|PMC|WHO|CI|HR|OS|PFS|KPS|MRI|IDH|MGMT|EGFR)', m.group(0))}
    a = {ALIAS.get(x, x) for x in a} - {None} - NOT_DRUG
    a = {x for x in a if not re.match(r'(?:cd|cxcl|il|gbm|who|rano)d', x)}
    return a


P3['agents'] = (P3.title.fillna('') + ' ' + P3.abstract.fillna('')).map(agents)
P3['year_n'] = pd.to_numeric(P3.year, errors='coerce')
NEG = re.compile(r'did not (?:significantly )?(?:improve|prolong|extend)|no (?:significant|statistically significant) (?:difference|improvement|benefit)|failed to|not (?:superior|associated with improved)|did not meet', re.I)
POS = re.compile(r'significantly (?:improved|prolonged|longer|increased) (?:overall survival|OS|survival)|improved overall survival|met (?:its|the) primary', re.I)
P3['outcome_hint'] = P3.abstract.fillna('').map(lambda s: 'negative' if NEG.search(s) else ('positive' if POS.search(s) else 'unclear'))
CT['agents'] = (CT.title.fillna('') + ' ' + CT.interventions.fillna('')).map(agents)

rows, by_agent = [], {}
for r in P2.itertuples():
    a = agents(f'{r.title} {r.abstract}')
    inv = sorted(a - BACKBONE) or sorted(a)
    yr = pd.to_numeric(r.year, errors='coerce')
    hits3 = P3[P3.agents.map(lambda s: bool(s & set(inv))) & ((P3.year_n >= yr) | pd.isna(yr))]
    hitsct = CT[CT.agents.map(lambda s: bool(s & set(inv)))]
    rows.append(dict(pmid=r.pmid, year=r.year, first=r.first, title=r.title, pfs6_pct=r.pfs6_pct, n_patients=r.n_patients,
                     beats_15=(r.pfs6_pct >= 15) if pd.notna(r.pfs6_pct) else None, beats_9=(r.pfs6_pct >= 9) if pd.notna(r.pfs6_pct) else None,
                     all_agents='|'.join(sorted(a)), linked_on='|'.join(inv), backbone_only=not (a - BACKBONE),
                     mri_interval=r.mri_interval, criteria=r.criteria, central_review=r.central_review,
                     n_rand_pubmed=len(hits3), rand_pmids='|'.join(hits3.pmid), rand_outcome_hints='|'.join(hits3.outcome_hint),
                     n_ct_phase3=len(hitsct), ct_ncts='|'.join(hitsct.nct), ct_status='|'.join(hitsct.status.astype(str))))
    for g in inv:
        by_agent.setdefault(g, []).append(rows[-1])

L = pd.DataFrame(rows)
L.to_csv('phase2_links.csv', index=False)
S = []
for g, rs in by_agent.items():
    d = pd.DataFrame(rs)
    h3 = P3[P3.agents.map(lambda s: g in s) & (P3.year_n >= pd.to_numeric(d.year, errors='coerce').min())]
    hc = CT[CT.agents.map(lambda s: g in s)]
    S.append(dict(agent=g, backbone=g in BACKBONE, n_phase2=len(d), pfs6_median=d.pfs6_pct.median(), pfs6_max=d.pfs6_pct.max(),
                  n_phase2_beats_15=int((d.pfs6_pct >= 15).sum()), first_phase2_year=pd.to_numeric(d.year, errors='coerce').min(),
                  n_rand_pubmed=len(h3), rand_neg=int((h3.outcome_hint == 'negative').sum()), rand_pos=int((h3.outcome_hint == 'positive').sum()),
                  first_rand_year=h3.year_n.min(), n_ct_phase3=len(hc), ct_completed=int((hc.status == 'COMPLETED').sum())))
S = pd.DataFrame(S).sort_values(['n_phase2_beats_15', 'n_phase2'], ascending=False)
S.to_csv('agent_summary.csv', index=False)
nb = S[~S.backbone]
log = dict(phase2_reports=len(L), with_any_agent=int((L.all_agents != '').sum()), backbone_only=int(L.backbone_only.sum()),
           reports_linked_to_randomised=int((L.n_rand_pubmed > 0).sum()), reports_linked_to_ct_phase3=int((L.n_ct_phase3 > 0).sum()),
           agents=len(S), nonbackbone_agents=len(nb), nonbackbone_agents_with_phase2_beating_15=int((nb.n_phase2_beats_15 > 0).sum()),
           of_those_with_randomised_report=int(((nb.n_phase2_beats_15 > 0) & (nb.n_rand_pubmed > 0)).sum()),
           of_those_with_ct_phase3=int(((nb.n_phase2_beats_15 > 0) & (nb.n_ct_phase3 > 0)).sum()))
json.dump(log, open('link_log.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(json.dumps(log, indent=1))
print(nb.head(40).to_string(index=False))
print('ALL DONE')
