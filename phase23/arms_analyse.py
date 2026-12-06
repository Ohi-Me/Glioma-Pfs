"""Analyses on the arm-level extraction (arms_final.jsonl) and the phase II table (p23_trials.csv).
PROVISIONAL until the extracted values are verified by two human reviewers.
  A. PFS6 shrinkage: phase II single-arm PFS6 of an agent vs PFS6 of the experimental arm with the same agent in a later
     randomised trial in recurrent glioma; log ratio; cluster bootstrap by agent; moderators = phase II assessment procedure
     (central reader, confirmation required, interval > 8 weeks, RANO-era criteria) and a stricter procedure in the randomised
     trial (central reader there but not in phase II); cluster-robust (CR1) regression.
  B. Contemporary control-arm benchmark: random-effects pooling (DerSimonian-Laird, Hartung-Knapp CI) of logit PFS6 of control
     arms in randomised recurrent-glioblastoma trials, by control type and era; meta-regression on year, reader, criteria, control type.
  C. New within-study reader pairs: arms reporting PFS by investigator AND by central review (candidates for Layer 3).
PFS6 is the reported value; where only median PFS is given, an exponential approximation 0.5^(6/median) is used in sensitivity
analyses only (flag derived=True).
Writes arms_results.json, arms_pairs.csv, arms_controls.csv, arms_reader_pairs.csv."""
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

exec(open('link.py', encoding='utf-8').read().split("P3['agents']")[0])   # agents(), BACKBONE
rng = np.random.default_rng(20261203)


def num(x):
    try:
        return float(re.findall(r'-?\d+(?:\.\d+)?', str(x))[0])
    except Exception:
        return np.nan


def inv(lst):
    out = set()
    for a in (lst if isinstance(lst, list) else [lst] if isinstance(lst, str) else []):
        out |= agents(str(a)) or {str(a).strip().lower()}
    return out - BACKBONE


def tf(x):
    return str(x).strip().lower() in ('true', '1', 'yes')


# ---------- arm table
yr = pd.read_csv('phase3_pubmed.csv', dtype={'pmid': str})[['pmid', 'year']].drop_duplicates('pmid')
rows = []
for j in map(json.loads, open('arms_final.jsonl', encoding='utf-8')):
    f = j['final'] or {}
    for a in (f.get('arms') or []):
        if not isinstance(a, dict):
            continue
        p6, med = num(a.get('pfs6_percent')), num(a.get('median_pfs_months'))
        if not np.isnan(p6) and p6 <= 1:      # proportion given instead of percent
            p6 = 100 * p6
        rows.append(dict(pmid=j['pmid'], text_source=j['text_source'], setting=str(f.get('setting')).lower(), tumour=str(f.get('tumour')).lower(),
                         phase=str(f.get('phase')), randomized=tf(f.get('is_randomized')), reader=str(f.get('reader')).lower(),
                         criteria=str(f.get('response_criteria')), confirmation=str(f.get('confirmation_required')).lower(),
                         interval=num(f.get('mri_interval_weeks')), label=a.get('label'), agents_raw='|'.join(map(str, a.get('agents') or [])),
                         inv=inv(a.get('agents')), control=tf(a.get('is_control')), n=num(a.get('n')), pfs6_rep=p6, median_pfs=med,
                         pfs6_c=num(a.get('pfs6_central_percent')), pfs6_i=num(a.get('pfs6_investigator_percent')),
                         mpfs_c=num(a.get('median_pfs_central_months')), mpfs_i=num(a.get('median_pfs_investigator_months'))))
AR = pd.DataFrame(rows).merge(yr, on='pmid', how='left')
from link_exclusions import keep_report, drop_agents   # hand-verified linkage corrections
AR = AR[AR.pmid.map(keep_report)].copy()
AR['inv'] = [drop_agents(p, s) for p, s in zip(AR.pmid, AR.inv)]
AR['year'] = pd.to_numeric(AR.year, errors='coerce')
AR['pfs6_der'] = np.where(AR.median_pfs > 0, 100 * 0.5 ** (6 / AR.median_pfs.where(AR.median_pfs > 0)), np.nan)
AR['pfs6_any'] = AR.pfs6_rep.fillna(AR.pfs6_der)
AR['derived'] = AR.pfs6_rep.isna() & AR.pfs6_der.notna()
AR['central'] = AR.reader.str.contains('central|both')
AR['elig'] = AR.randomized & AR.phase.str.upper().str.contains('II') & AR.setting.eq('recurrent') & ~AR.tumour.eq('other')
out = dict(note='PROVISIONAL: model-assisted extraction, not yet verified by human reviewers',
           counts=dict(arms=len(AR), trials=AR.pmid.nunique(), eligible_recurrent_arms=int(AR.elig.sum()),
                       eligible_with_reported_pfs6=int((AR.elig & AR.pfs6_rep.notna()).sum()),
                       eligible_with_pfs6_any=int((AR.elig & AR.pfs6_any.notna()).sum())))

# ---------- A. shrinkage
P2 = pd.read_csv('p23_trials.csv', dtype={'pmid': str})
P2 = P2[P2.inc.astype(str).str.lower().eq('true')].copy()
P2['invs'] = P2.investigational.fillna('').map(lambda s: {x for x in s.split('|') if x})
P2['confirm_yes'] = P2.confirmation_required.astype(str).str.lower().eq('yes')
P2['long_int'] = P2.interval > 8
P2['central'] = P2.central.astype(str).str.lower().eq('true')
P2['rano'] = P2.rano_era.astype(str).str.lower().eq('true')
EXP = AR[AR.elig & ~AR.control & AR.pfs6_any.notna()]
CTL = AR[AR.elig & AR.control & AR.pfs6_any.notna()]
pairs = []
for _, t in P2.iterrows():
    for g in sorted(t.invs):   # fixed order, so pair order and the cluster bootstrap are reproducible
        m = EXP[EXP.inv.map(lambda s: g in s) & ((EXP.year >= t.year) | EXP.year.isna()) & (EXP.pmid != t.pmid)]
        for _, r in m.iterrows():
            c = CTL[CTL.pmid == r.pmid]
            pairs.append(dict(agent=g, p2_pmid=t.pmid, p2_year=t.year, p2_pfs6=t.pfs6, go15=t.pfs6 >= 15, p2_central=t.central,
                              p2_confirm=t.confirm_yes, p2_long_int=bool(t.long_int), p2_interval=t.interval, p2_rano=t.rano,
                              r_pmid=r.pmid, r_year=r.year, r_label=r.label, r_pfs6=r.pfs6_any, r_derived=bool(r.derived), r_n=r.n,
                              r_central=bool(r.central), ctl_pfs6=c.pfs6_any.mean() if len(c) else np.nan))
PR = pd.DataFrame(pairs)


def shrink(d):
    d = d[(d.p2_pfs6 > 0) & (d.r_pfs6 > 0)].copy()
    if d.empty:
        return dict(pairs=0)
    d['lr'] = np.log(d.r_pfs6 / d.p2_pfs6)
    ag = d.agent.unique()
    boot = []
    for _ in range(4000):
        s = rng.choice(ag, len(ag))
        boot.append(np.concatenate([d.lr[d.agent == a].to_numpy() for a in s]).mean())
    gm = float(np.exp(d.lr.mean()))
    ctl = d.dropna(subset=['ctl_pfs6'])
    return dict(pairs=len(d), agents=len(ag), phase2_trials=d.p2_pmid.nunique(), rand_trials=d.r_pmid.nunique(),
                median_phase2_pfs6=round(float(d.p2_pfs6.median()), 1), median_rand_pfs6=round(float(d.r_pfs6.median()), 1),
                geo_mean_ratio_rand_over_phase2=round(gm, 3), ci95_cluster_boot=[round(float(np.exp(np.percentile(boot, 2.5))), 3), round(float(np.exp(np.percentile(boot, 97.5))), 3)],
                pct_pairs_rand_lower=round(100 * float((d.lr < 0).mean()), 1),
                wilcoxon_p=round(float(stats.wilcoxon(d.lr).pvalue), 5) if len(d) >= 6 else None,
                with_control=len(ctl), median_rand_control_pfs6=round(float(ctl.ctl_pfs6.median()), 1) if len(ctl) else None,
                pct_phase2_above_rand_control=round(100 * float((ctl.p2_pfs6 > ctl.ctl_pfs6).mean()), 1) if len(ctl) else None,
                pct_rand_exp_above_rand_control=round(100 * float((ctl.r_pfs6 > ctl.ctl_pfs6).mean()), 1) if len(ctl) else None)


def cr1(d, cols, cluster='agent'):
    d = d.dropna(subset=cols + ['lr'])
    X = np.column_stack([np.ones(len(d))] + [d[c].astype(float) for c in cols])
    y = d.lr.to_numpy(float)
    if len(d) <= X.shape[1] + 2:
        return dict(n=len(d), note='too few pairs')
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    G = d[cluster].to_numpy()
    for g in np.unique(G):
        s = X[G == g].T @ e[G == g]
        meat += np.outer(s, s)
    k, n, p = len(np.unique(G)), len(y), X.shape[1]
    V = XtXi @ meat @ XtXi * (k / (k - 1)) * ((n - 1) / (n - p))
    se = np.sqrt(np.diag(V))
    pv = 2 * stats.t.sf(np.abs(b / se), max(k - 1, 1))
    return dict(n=n, clusters=k, coef={c: dict(ratio=round(float(np.exp(bb)), 3), ci95=[round(float(np.exp(bb - stats.t.ppf(.975, max(k - 1, 1)) * s)), 3),
                                                                                            round(float(np.exp(bb + stats.t.ppf(.975, max(k - 1, 1)) * s)), 3)], p=round(float(pp), 4))
                                       for c, bb, s, pp in zip(['intercept'] + cols, b, se, pv)})


res_A = {}
if len(PR):
    PR['stricter_in_rand'] = PR.r_central & ~PR.p2_central
    for name, d in (('all_pairs', PR), ('go15_pairs', PR[PR.go15]), ('go15_reported_only', PR[PR.go15 & ~PR.r_derived]), ('nogo_pairs', PR[~PR.go15])):
        res_A[name] = shrink(d)
    D = PR[(PR.p2_pfs6 > 0) & (PR.r_pfs6 > 0)].copy()
    D['lr'] = np.log(D.r_pfs6 / D.p2_pfs6)
    for c in ('p2_central', 'p2_confirm', 'p2_long_int', 'p2_rano', 'stricter_in_rand', 'go15'):
        D[c] = D[c].astype(float)
    res_A['moderators_univariable'] = {c: cr1(D, [c]) for c in ('p2_central', 'p2_confirm', 'p2_long_int', 'p2_rano', 'stricter_in_rand')}
    res_A['moderators_multivariable_with_go'] = cr1(D, ['go15', 'p2_central', 'p2_confirm', 'p2_rano'])
    PR.to_csv('arms_pairs.csv', index=False)
out['A_shrinkage'] = res_A

# ---------- B. control-arm benchmark
C = AR[AR.elig & AR.control].copy()
C['ctype'] = C.agents_raw.str.lower().map(lambda s: 'lomustine' if re.search('lomustine|ccnu', s) and 'bevacizumab' not in s
                                          else 'bevacizumab' if 'bevacizumab' in s and not re.search('lomustine|ccnu', s)
                                          else 'lomustine+bevacizumab' if 'bevacizumab' in s else 'other')
C['rano'] = C.criteria.str.contains('RANO')


def dl(p, n):
    p = np.clip(np.asarray(p, float) / 100, .005, .995)
    n = np.asarray(n, float)
    y, v = np.log(p / (1 - p)), 1 / (n * p * (1 - p))
    k = len(y)
    if k < 3:
        return None
    w = 1 / v
    mu_f = np.sum(w * y) / w.sum()
    Q = np.sum(w * (y - mu_f) ** 2)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (v + tau2)
    mu = np.sum(ws * y) / ws.sum()
    q = np.sum(ws * (y - mu) ** 2) / (k - 1)
    se = np.sqrt(max(q, 1e-12) / ws.sum())
    t = stats.t.ppf(.975, k - 1)
    ex = lambda x: round(float(100 / (1 + np.exp(-x))), 1)
    return dict(k=k, patients=int(n.sum()), pooled_pfs6=ex(mu), ci95=[ex(mu - t * se), ex(mu + t * se)],
                pi95=[ex(mu - t * np.sqrt(tau2 + se ** 2)), ex(mu + t * np.sqrt(tau2 + se ** 2))], tau2=round(float(tau2), 3),
                I2=round(float(max(0, (Q - (k - 1)) / Q)) if Q > 0 else 0, 2), tau2_=tau2)


res_B = {}
for lab, col in (('reported', 'pfs6_rep'), ('reported_or_derived', 'pfs6_any')):
    d = C.dropna(subset=[col, 'n'])
    d = d[d.n > 0]
    r = {'all': dl(d[col], d.n), 'year>=2010': dl(d[d.year >= 2010][col], d[d.year >= 2010].n)}
    for ct, g in d.groupby('ctype'):
        r[f'type={ct}'] = dl(g[col], g.n)
    for kk, g in (('central_reader', d[d.central]), ('local_reader', d[~d.central])):
        r[kk] = dl(g[col], g.n)
    r['pct_arms_ge15'] = round(100 * float((d[col] >= 15).mean()), 1) if len(d) else None
    r['pct_arms_ge9'] = round(100 * float((d[col] >= 9).mean()), 1) if len(d) else None
    # meta-regression (WLS with weights 1/(v + tau2), HC1 errors)
    if len(d) >= 8:
        p = np.clip(d[col].to_numpy(float) / 100, .005, .995)
        y, v = np.log(p / (1 - p)), 1 / (d.n.to_numpy(float) * p * (1 - p))
        tau2 = (r['all'] or {}).get('tau2_', 0)
        cols = ['year', 'central', 'rano', 'lom']
        dd = d.assign(lom=d.ctype.eq('lomustine'))
        X = np.column_stack([np.ones(len(dd))] + [dd[c].astype(float).fillna(dd[c].astype(float).mean()) for c in cols])
        W = 1 / (v + tau2)
        XtWXi = np.linalg.pinv(X.T @ (X * W[:, None]))
        b = XtWXi @ X.T @ (W * y)
        e = y - X @ b
        V = XtWXi @ (X.T * (W * e) ** 2) @ X @ XtWXi * len(y) / (len(y) - X.shape[1])
        se = np.sqrt(np.diag(V))
        r['meta_regression_logit'] = {c: dict(b=round(float(bb), 3), odds_ratio=round(float(np.exp(bb)), 3), p=round(float(2 * stats.t.sf(abs(bb / s), len(y) - X.shape[1])), 4))
                                      for c, bb, s in zip(['intercept'] + cols, b, se)}
    for v_ in r.values():
        if isinstance(v_, dict):
            v_.pop('tau2_', None)
    res_B[lab] = r
C.drop(columns=['inv']).to_csv('arms_controls.csv', index=False)
out['B_control_benchmark'] = res_B

# ---------- C. investigator vs central pairs within the same arm
RP = AR[(AR.pfs6_c.notna() & AR.pfs6_i.notna()) | (AR.mpfs_c.notna() & AR.mpfs_i.notna())].copy()
RP['ratio_pfs6_inv_over_central'] = RP.pfs6_i / RP.pfs6_c
RP['ratio_median_inv_over_central'] = RP.mpfs_i / RP.mpfs_c
RP.drop(columns=['inv']).to_csv('arms_reader_pairs.csv', index=False)
out['C_reader_pairs'] = dict(arms=len(RP), trials=RP.pmid.nunique(), pmids=sorted(RP.pmid.unique().tolist()),
                             median_ratio_pfs6=round(float(RP.ratio_pfs6_inv_over_central.median()), 3) if RP.ratio_pfs6_inv_over_central.notna().any() else None,
                             median_ratio_median_pfs=round(float(RP.ratio_median_inv_over_central.median()), 3) if RP.ratio_median_inv_over_central.notna().any() else None)

json.dump(out, open('arms_results.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
print('ALL DONE')
