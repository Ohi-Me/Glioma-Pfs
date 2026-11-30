"""PubMed helper: search + fetch to list of dicts. Usage as module or CLI."""
import requests,time,sys,re
from lxml import etree
B="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
def get(u,p,post=False):
    for k in range(6):
        try:
            r=requests.post(B+u,data=p,timeout=90) if post else requests.get(B+u,params=p,timeout=60)
            if r.status_code==200: return r
        except Exception: pass
        time.sleep(1.5*(k+1))
    raise RuntimeError(u)
def search(q,n=10000,sort='relevance'):
    j=get('esearch.fcgi',dict(db='pubmed',term=q,retmax=n,retmode='json',sort=sort)).json()['esearchresult']; time.sleep(.4)
    return int(j['count']),j['idlist'],j.get('querytranslation','')
def fetch(ids):
    out=[]
    for i in range(0,len(ids),200):
        x=etree.fromstring(get('efetch.fcgi',dict(db='pubmed',id=','.join(ids[i:i+200]),retmode='xml'),True).content); time.sleep(.4)
        for a in x.findall('.//PubmedArticle'):
            g=lambda p:(''.join(a.find(p).itertext()).strip() if a.find(p) is not None else '')
            au=a.findall('.//Author'); fa=(au[0].findtext('LastName') or au[0].findtext('CollectiveName') or '') if au else ''
            doi=[e.text for e in a.findall('./PubmedData/ArticleIdList/ArticleId') if e.get('IdType')=='doi']
            ab=' '.join((e.get('Label','')+': ' if e.get('Label') else '')+''.join(e.itertext()) for e in a.findall('.//Abstract/AbstractText'))
            yr=g('.//JournalIssue/PubDate/Year') or g('.//JournalIssue/PubDate/MedlineDate')[:4]
            ed=a.find('.//ArticleDate'); ed='-'.join(ed.findtext(t) for t in('Year','Month','Day')) if ed is not None else ''
            out.append(dict(pmid=g('.//PMID'),year=yr,epub=ed,first=fa,n_auth=len(au),journal=g('.//MedlineTA'),title=g('.//ArticleTitle'),doi=doi[0] if doi else '',
              types='|'.join(e.text for e in a.findall('.//PublicationType')),kw='|'.join(''.join(e.itertext()) for e in a.findall('.//Keyword')),abstract=ab))
    return out
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf8')
    n=int(sys.argv[1]); ab=int(sys.argv[2])
    for q in sys.argv[3:]:
        c,ids,_=search(q,n); print(f'\n### [{c}] {q}')
        for r in fetch(ids[:n]):
            print(f"- {r['pmid']} {r['first']} {r['year']} {r['journal']} | {r['title']} | {r['doi']}")
            if ab: print('    ',r['abstract'][:ab])
