"""Control arms by population, meta-regression and alternative go thresholds.
1. Control arms: glioblastoma-only versus mixed high-grade glioma trials; heterogeneity explained by meta-regression
   (treatment type, population, registry source, derived value, era); within-type I2.
2. Observed go thresholds 15/20/25/30%: number of go drugs, how many were later tested in randomised recurrent-disease
   trials and succeeded, and the phase II -> randomised PFS6 ratio among pairs selected at each threshold.
3. Simulated go thresholds: single-stage design against 15/20/25/30%, with typical and procedure-matched assessment,
   for control PFS6 of 15, 20 and 25% (full-text procedure shares).
Writes r6_results.json, r6_threshold_sim.csv."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

rng0 = np.random.default_rng(20261205)
logitf = lambda p: np.log(p / (1 - p))
ex = lambda x: round(float(100 / (1 + np.exp(-x))), 1)


def dl(y, v):
    w = 1 / v
    mu_f = np.sum(w * y) / w.sum()
    Q = float(np.sum(w * (y - mu_f) ** 2))
    k = len(y)
    tau2 = max(0., (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    return tau2, Q


def pool(p, n):
    p = np.clip(np.asarray(p, float) / 100, .005, .995)
    n = np.asarray(n, float)
    y, v = logitf(p), 1 / (n * p * (1 - p))
    k = len(y)
    if k < 2:
        return dict(k=k, patients=int(n.sum()), values=[round(100 * float(x), 1) for x in p])
    tau2, Q = dl(y, v)
    ws = 1 / (v + tau2)
    mu = np.sum(ws * y) / ws.sum()
    se = np.sqrt(max(np.sum(ws * (y - mu) ** 2) / (k - 1), 1e-12) / ws.sum())
    t = stats.t.ppf(.975, k - 1)
    tp = stats.t.ppf(.975, max(k - 2, 1))
    return dict(k=k, patients=int(n.sum()), pooled=ex(mu), ci95=[ex(mu - t * se), ex(mu + t * se)],
                pi95=[ex(mu - tp * np.sqrt(tau2 + se ** 2)), ex(mu + tp * np.sqrt(tau2 + se ** 2))] if k >= 3 else None,
                tau=round(float(np.sqrt(tau2)), 3), I2=round(max(0., (Q - (k - 1)) / Q) if Q > 0 else 0., 2))


def metareg(y, v, X):
    """mixed-effects meta-regression, method-of-moments residual tau2"""
    k, p = X.shape
    W = np.diag(1 / v)
    XtWX = X.T @ W @ X
    b_f = np.linalg.solve(XtWX, X.T @ W @ y)
    QE = float(np.sum((y - X @ b_f) ** 2 / v))
    P = W - W @ X @ np.linalg.solve(XtWX, X.T @ W)
    tau2r = max(0., (QE - (k - p)) / np.trace(P))
    Ws = np.diag(1 / (v + tau2r))
    cov = np.linalg.inv(X.T @ Ws @ X)
    b = cov @ X.T @ Ws @ y
    return b, np.sqrt(np.diag(cov)), tau2r


B = pd.read_csv('bench2_arms.csv', dtype={'id': str})
B = B[~B.duplicate_of_literature.astype(str).str.lower().eq('true')].dropna(subset=['n'])
B = B[B.n > 0].copy()
lit_year = pd.read_csv('arms_controls.csv', dtype={'pmid': str}).drop_duplicates('pmid').set_index('pmid').year
B['year'] = [lit_year.get(i) if s == 'literature' else np.nan for i, s in zip(B.id, B.source)]
B['type'] = B.ctype.map({'bevacizumab': 'bevacizumab-containing', 'lomustine+bevacizumab': 'bevacizumab-containing',
                         'lomustine': 'lomustine without bevacizumab', 'other': 'other'})
B['gbm'] = B.gbm_only.astype(str).str.lower().eq('true')
B['derived'] = B.pfs6_rep.isna() & B.pfs6_any.notna()
C = {}
d = B.dropna(subset=['pfs6_any']).copy()
C['arms'] = d[['source', 'id', 'n', 'pfs6_rep', 'pfs6_any', 'type', 'gbm', 'derived', 'year']].to_dict('records')
C['population'] = {'glioblastoma only': pool(d[d.gbm].pfs6_any, d[d.gbm].n), 'mixed high-grade glioma': pool(d[~d.gbm].pfs6_any, d[~d.gbm].n)}
C['type_by_population'] = {f'{ty} | {"GBM only" if g_ else "mixed HGG"}': pool(x.pfs6_any, x.n) for (ty, g_), x in d.groupby(['type', 'gbm'])}
C['by_type'] = {ty: pool(x.pfs6_any, x.n) for ty, x in d.groupby('type')}
C['all'] = pool(d.pfs6_any, d.n)
C['counts'] = dict(arms=len(d), gbm_only=int(d.gbm.sum()), mixed=int((~d.gbm).sum()), registry=int(d.source.eq('ctgov').sum()), derived=int(d.derived.sum()))
p = np.clip(d.pfs6_any.to_numpy(float) / 100, .005, .995)
y, v = logitf(p), 1 / (d.n.to_numpy(float) * p * (1 - p))
tau2_all, _ = dl(y, v)
cov = {'bevacizumab-containing': d.type.eq('bevacizumab-containing'), 'lomustine without bevacizumab': d.type.eq('lomustine without bevacizumab'),
       'glioblastoma only': d.gbm, 'registry source': d.source.eq('ctgov'), 'derived from median': d.derived}
X = np.column_stack([np.ones(len(d))] + [c.to_numpy(float) for c in cov.values()])
b, se, tau2r = metareg(y, v, X)
C['meta_regression'] = dict(reference='other control, mixed high-grade glioma, literature, reported value', tau2_total=round(tau2_all, 3),
                            tau2_residual=round(tau2r, 3), share_explained=round(1 - tau2r / tau2_all, 2) if tau2_all > 0 else None,
                            terms={k: dict(odds_ratio=round(float(np.exp(b[i + 1])), 2),
                                           ci95=[round(float(np.exp(b[i + 1] - 1.96 * se[i + 1])), 2), round(float(np.exp(b[i + 1] + 1.96 * se[i + 1])), 2)],
                                           p=round(float(2 * stats.norm.sf(abs(b[i + 1] / se[i + 1]))), 3)) for i, k in enumerate(cov)})
lit = d[d.source.eq('literature') & d.year.notna()]
if len(lit) > 5:
    pl = np.clip(lit.pfs6_any.to_numpy(float) / 100, .005, .995)
    Xl = np.column_stack([np.ones(len(lit)), lit.type.eq('bevacizumab-containing').to_numpy(float), (lit.year.to_numpy(float) - 2015) / 10])
    bl, sel, _ = metareg(logitf(pl), 1 / (lit.n.to_numpy(float) * pl * (1 - pl)), Xl)
    C['era_literature'] = dict(k=len(lit), odds_ratio_per_decade=round(float(np.exp(bl[2])), 2),
                               ci95=[round(float(np.exp(bl[2] - 1.96 * sel[2])), 2), round(float(np.exp(bl[2] + 1.96 * sel[2])), 2)],
                               p=round(float(2 * stats.norm.sf(abs(bl[2] / sel[2]))), 3))

# ---------- observed thresholds
A = pd.read_csv('p23_agents.csv')
L = pd.read_csv('linkage_table.csv')
L['succ'] = L['success credited to drug'].astype(str).str.lower().eq('true')
P = pd.read_csv('arms_pairs.csv', dtype={'p2_pmid': str, 'r_pmid': str})
P = P[(P.p2_pfs6 > 0) & (P.r_pfs6 > 0)]


def gm_boot(df):
    if len(df) == 0:
        return None
    lr = np.log(df.r_pfs6 / df.p2_pfs6).to_numpy()
    by = {g_: np.log(x.r_pfs6 / x.p2_pfs6).to_numpy() for g_, x in df.groupby('agent')}
    drugs = list(by)
    bs = [np.mean(np.concatenate([by[g_] for g_ in rng0.choice(drugs, len(drugs))])) for _ in range(4000)]
    return dict(pairs=len(df), drugs=len(drugs), ratio=round(float(np.exp(lr.mean())), 2),
                ci95=[round(float(np.exp(np.percentile(bs, 2.5))), 2), round(float(np.exp(np.percentile(bs, 97.5))), 2)])


O = {}
for t in (15, 20, 25, 30):
    go = set(A[A.pfs6_max >= t].agent)
    rec = L[L.drug.isin(go) & L.setting.eq('recurrent')]
    anyr = L[L.drug.isin(go)]
    O[str(t)] = dict(go_drugs=len(go), tested_recurrent=int(rec.drug.nunique()), success_recurrent=int(rec.groupby('drug').succ.any().sum()),
                     tested_any=int(anyr.drug.nunique()), success_any=int(anyr.groupby('drug').succ.any().sum()),
                     pair_ratio=gm_boot(P[P.p2_pfs6 >= t]))

# ---------- simulated thresholds (same inputs as the decision model, full-text procedure shares)
os.environ['FT_ONLY'] = '1'
g = {}
exec(open('decision_model.py', encoding='utf-8').read().split('rows = []')[0], g)
share_central, share_confirm, iv, nn, kcrit, expit, logit = (g[k] for k in ('share_central', 'share_confirm', 'iv', 'nn', 'kcrit', 'expit', 'logit'))
rng = np.random.default_rng(20261206)
BARS = (0.15, 0.20, 0.25, 0.30)
KC = {b_: np.array([kcrit(n, b_) if n >= 1 else 0 for n in range(301)]) for b_ in BARS}
OUTER, INNER, TAU, OR, PI, PACT = 80, 20000, 0.4, 2.0, 0.10, 0.80
rows = []
for p0m in (0.15, 0.20, 0.25):
    acc = {}
    for _ in range(OUTER):
        f_reader = np.exp(rng.normal(np.log(1.35), (np.log(1.64) - np.log(1.11)) / 3.92))
        f_conf = np.exp(rng.uniform(np.log(1.06), np.log(1.54)))
        slope = rng.uniform(0.015, 0.025)
        p0 = expit(rng.normal(logit(p0m), (logit(.285) - logit(.136)) / 3.92))
        active = rng.random(INNER) < PI
        mu = logit(p0) + np.where(active, np.log(OR), 0.)
        p2t = expit(mu + rng.normal(0, TAU, INNER))
        central = rng.random(INNER) < share_central
        conf = rng.random(INNER) < share_confirm
        I = rng.choice(iv, INNER)
        infl = np.where(central, 1., f_reader) * np.where(conf, 1., f_conf) * np.exp(slope * (I - 8))
        n = rng.choice(nn, INNER)
        xt = rng.binomial(n, np.clip(p2t * infl, 0, .97))
        xr = rng.binomial(n, p2t)
        for b_ in BARS:
            for lab, x in (('typical', xt), ('matched', xr)):
                gsel = x >= KC[b_][n]
                if gsel.sum() == 0:
                    continue
                ppv = active[gsel].mean()
                a = acc.setdefault((b_, lab), dict(go=[], ppv=[], succ=[], miss=[]))
                a['go'].append(gsel.mean())
                a['ppv'].append(ppv)
                a['succ'].append(ppv * PACT + (1 - ppv) * .025)
                a['miss'].append(1 - gsel[active].mean())   # truly active drugs stopped
    for (b_, lab), a in acc.items():
        rows.append(dict(control_pfs6=p0m, bar=b_, assessment=lab, p_go=round(float(np.mean(a['go'])), 3),
                         false_go_share=round(1 - float(np.mean(a['ppv'])), 3), rand_success=round(float(np.mean(a['succ'])), 3),
                         active_drugs_stopped=round(float(np.mean(a['miss'])), 3)))
S = pd.DataFrame(rows).sort_values(['control_pfs6', 'assessment', 'bar'])
S.to_csv('r6_threshold_sim.csv', index=False)
res = dict(controls=C, observed_thresholds=O, simulated_thresholds=S.to_dict('records'))
json.dump(res, open('r6_results.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items()} | {'controls': {k: v for k, v in C.items() if k != 'arms'}}, indent=1, default=str))
print('ALL DONE')
