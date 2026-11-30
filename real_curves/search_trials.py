"""PubMed search for recurrent-glioma and meningioma trials with open-access full text; writes candidates.csv."""
import pm,requests,re,sys,time,json,pandas as pd
sys.stdout.reconfigure(encoding='utf8')
Q={'rGBM':'("recurrent glioblastoma"[ti] OR "recurrent malignant glioma"[ti] OR "recurrent high-grade glioma"[ti] OR "progressive glioblastoma"[ti] OR "recurrent glioma"[ti] OR "relapsed glioblastoma"[ti]) AND (Clinical Trial, Phase II[pt] OR Clinical Trial, Phase III[pt] OR Randomized Controlled Trial[pt] OR "phase 2"[ti] OR "phase II"[ti]) AND "progression-free"[tiab] AND ("pubmed pmc"[sb])',
'MEN':'(meningioma[ti]) AND (Clinical Trial[pt] OR "phase 2"[ti] OR "phase II"[ti] OR trial[ti]) AND ("progression-free"[tiab] OR PFS[tiab]) AND ("pubmed pmc"[sb])'}
R=[]
for g,q in Q.items():
    for r in pm.fetch(pm.search(q,400)[1]): r['group']=g; R.append(r)
ids=[r['pmid'] for r in R]; m={}
for i in range(0,len(ids),100):
    j=requests.get('https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/',params=dict(ids=','.join(ids[i:i+100]),format='json',tool='glioma-pfs',email=''),timeout=60).json()
    for x in j.get('records',[]): m[str(x.get('pmid'))]=x.get('pmcid')
print(len(m),flush=True); out=[]
for r in R:
    p=m.get(r['pmid']); 
    if not p: continue
    for k in range(3):
        try: x=requests.get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi',params=dict(db='pmc',id=p[3:],retmode='xml'),timeout=60).text; break
        except Exception: time.sleep(3)
    time.sleep(.4)
    body='<body' in x; t=re.sub(r'\s+',' ',re.sub(r'<[^>]+>',' ',x))
    figs=[]
    for f in re.findall(r'<fig[ >].*?</fig>',x,re.S):
        cap=re.sub(r'\s+',' ',re.sub(r'<[^>]+>',' ',f)); h=re.search(r'xlink:href="([^"]+)"',f)
        if re.search(r'progression[- ]free|PFS',cap,re.I) and re.search(r'Kaplan|surviv|curve',cap,re.I): figs.append((h.group(1) if h else '',cap[:260]))
    sch=[t[max(0,a.start()-110):a.end()+70] for a in re.finditer(r'(every|each) (?:\w+ )?(?:other )?(\d+|two|three|four|six|eight|nine|twelve)[ -]?(?:\(\w+\) )?(weeks?|months?|cycles?)',t) if re.search(r'MRI|imag|scan|tumou?r (assess|eval)|radiolog|RANO|response|Macdonald|disease',t[max(0,a.start()-160):a.end()+120],re.I)][:3]
    pf=[t[max(0,a.start()-100):a.end()+140] for a in re.finditer(r'PFS-?6|PFS ?at ?6|6[- ]month (?:PFS|progression)|six[- ]month progression',t)][:3]
    lic=re.search(r'creativecommons.org/licenses/([a-z\-]+)',x); sd=bool(re.search(r'[Ss]ource [Dd]ata',t))
    out.append(dict(group=r['group'],pmid=r['pmid'],pmcid=p,first=r['first'],year=r['year'],journal=r['journal'],title=r['title'],fulltext=body,licence=lic.group(1) if lic else '',nfig=len(figs),figs=json.dumps(figs),schedule=' || '.join(sch),pfs6=' || '.join(pf),source_data=sd))
d=pd.DataFrame(out); d.to_csv('candidates.csv',index=False)
print(len(d),'fulltext',d.fulltext.sum(),'with PFS KM fig',(d.nfig>0).sum(),'schedule text',(d.schedule!='').sum(),'both',((d.nfig>0)&(d.schedule!='')).sum(),'pfs6',(d.pfs6!='').sum()); print(d[d.nfig>0].licence.value_counts().to_dict()); print(pd.crosstab(d.group,d.nfig>0)); print(d.source_data.sum())
