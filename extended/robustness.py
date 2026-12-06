"""Robustness and validation analyses.
A. Survival assumption: PFS6 values derived from median PFS under Weibull shapes k = 0.8, 1.0 (exponential), 1.2, 1.5;
   effect on the phase II -> randomised PFS6 ratio and on pooled control-arm PFS6.
B. Selection model, wider validation: randomised arms of drugs with phase II data from the arm extraction plus the survival
   fields (main pipeline and Europe PMC); leave one drug out, temporal cut-offs 2010-2019, bootstrap CIs (resampling drugs) for the
   RMSE difference, calibration slope and intercept.
C. Populations: recurrent glioblastoma only vs mixed high-grade glioma phase II trials (PFS6, go drugs and their randomised
   outcome, selection model, PFS6 ratio).
D. MU-Glioma-Post: automated segmentation volumes vs recorded progression (independent automated reader), for patients whose
   enhancing-tumour rows match their number of MRI dates.
Writes robustness_results.json, validation_arms.csv"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

rng = np.random.default_rng(2026)
P23 = '../phase23/'
import sys
sys.path.insert(0, P23)
from link_exclusions import keep_report, drop_agents
out = {}
lg = lambda p: np.log(p / (1 - p))
ex = lambda x: 1 / (1 + np.exp(-x))
num = lambda s: pd.to_numeric(s, errors='coerce')


def rj(fn):
    try:
        return [json.loads(x) for x in open(fn, encoding='utf-8')]
    except FileNotFoundError:
        return []


def fnum(x):
    try:
        return float(str(x).replace('%', '').strip())
    except Exception:
        return np.nan


# ---------- A. survival assumption ----------
def weib_from_exp(p_exp, k):
    """p_exp was derived as 100*0.5^(6/m); recover m and recompute with Weibull shape k."""
    m = 6 * np.log(2) / np.log(100 / p_exp)
    return 100 * 0.5 ** ((6 / m) ** k)


A = pd.read_csv(P23 + 'arms_pairs.csv')
A['go15'] = A['go15'].astype(str).eq('True'); A['r_derived'] = A['r_derived'].astype(str).eq('True')
for c in ('p2_pfs6', 'r_pfs6'):
    A[c] = num(A[c])


def gm_ratio(d, B=4000):
    d = d[(d.p2_pfs6 > 0) & (d.r_pfs6 > 0)].copy()
    d['lr'] = np.log(d.r_pfs6 / d.p2_pfs6)
    ag = d.agent.unique()
    boot = [np.concatenate([d.lr[d.agent == a].to_numpy() for a in rng.choice(ag, len(ag))]).mean() for _ in range(B)]
    return dict(pairs=len(d), drugs=len(ag), ratio=round(float(np.exp(d.lr.mean())), 3),
                ci95=[round(float(np.exp(np.percentile(boot, 2.5))), 3), round(float(np.exp(np.percentile(boot, 97.5))), 3)])


def pool(p, n):
    p = np.clip(np.asarray(p, float) / 100, .005, .995); n = np.asarray(n, float)
    y, v = lg(p), 1 / (n * p * (1 - p))
    k = len(y)
    if k < 3:
        return None
    w = 1 / v; mf = np.sum(w * y) / w.sum(); Q = np.sum(w * (y - mf) ** 2)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (v + t2); mu = np.sum(ws * y) / ws.sum()
    se = np.sqrt(max(np.sum(ws * (y - mu) ** 2) / (k - 1), 1e-12) / ws.sum()); t = stats.t.ppf(.975, k - 1)
    return dict(k=k, pooled=round(100 * float(ex(mu)), 1), ci95=[round(100 * float(ex(mu - t * se)), 1), round(100 * float(ex(mu + t * se)), 1)])


B2 = pd.read_csv(P23 + 'bench2_arms.csv')
B2 = B2[B2['duplicate_of_literature'].astype(str) != 'True'].copy()
for c in ('n', 'pfs6_rep', 'median', 'pfs6_any'):
    B2[c] = num(B2[c])
B2['derived'] = B2['pfs6_rep'].isna() & B2['median'].notna()
B2['n'] = B2['n'].fillna(B2['n'].median())
B2 = B2[B2['pfs6_any'].notna() | B2['derived']]
sa = {}
for k in (0.8, 1.0, 1.2, 1.5):
    Ak = A.copy()
    Ak.loc[Ak.r_derived, 'r_pfs6'] = weib_from_exp(Ak.loc[Ak.r_derived, 'r_pfs6'], k)
    Bk = B2.copy()
    Bk.loc[Bk.derived, 'pfs6_any'] = 100 * 0.5 ** ((6 / Bk.loc[Bk.derived, 'median']) ** k)
    lom = Bk[(Bk.ctype == 'lomustine') & (Bk.gbm_only.astype(str) == 'True')]
    sa[f'k={k}'] = dict(pfs6_ratio_go15=gm_ratio(Ak[Ak.go15]),
                        control_bevacizumab=pool(Bk[Bk.ctype == 'bevacizumab'].pfs6_any, Bk[Bk.ctype == 'bevacizumab'].n),
                        control_lomustine_gbm_only=pool(lom.pfs6_any, lom.n), control_all=pool(Bk.pfs6_any, Bk.n))
out['survival_assumption'] = dict(note='derived PFS6 = 100*0.5^((6/median)^k); k = 1 is the exponential assumption used in the paper',
                                  derived_pairs=int(A.r_derived.sum()), derived_control_arms=int(B2.derived.sum()), results=sa)
print('A', json.dumps(sa)[:900], flush=True)

# ---------- B. selection model, wider validation ----------
T = pd.read_csv(P23 + 'p23_trials.csv')
T['pfs6'] = num(T['pfs6'])
T = T[(T['inc'].astype(str) == 'True') & T['pfs6'].notna()].copy()
T['n'] = num(T['n_enrolled'])
T['drug'] = T['investigational'].astype(str).str.strip().str.lower()
T['year'] = num(T['year'])


def logit_obs(pct, n):
    n = np.where(np.isfinite(n) & (n > 0), n, np.nanmedian(n))
    p = (pct / 100 * n + 0.5) / (n + 1)
    return lg(p), 1 / ((n + 1) * p * (1 - p))


T['y'], T['v'] = logit_obs(T['pfs6'].to_numpy(float), T['n'].to_numpy(float))
T['x_bev'] = T['backbone'].astype(str).str.lower().str.contains('bevacizumab').astype(float)
T['x_mixed'] = T['population'].astype(str).str.lower().str.contains('mixed|anaplastic').astype(float)
XM = ['x_bev', 'x_mixed']


def fit(T):
    groups = [(g['y'].to_numpy(), g['v'].to_numpy(), g[XM].to_numpy()) for _, g in T.groupby('drug')]

    def nll(p):
        mu, b, t2, s2 = p[0], p[1:3], np.exp(2 * p[3]), np.exp(2 * p[4])
        tot = 0.0
        for y, v, X in groups:
            r = y - mu - X @ b
            C = np.diag(v + s2) + t2
            tot += 0.5 * (np.linalg.slogdet(C)[1] + r @ np.linalg.solve(C, r))
        return tot
    r = minimize(nll, [T['y'].mean(), 0, 0, np.log(.4), np.log(.5)], method='Nelder-Mead', options=dict(maxiter=20000, xatol=1e-7, fatol=1e-9))
    r = minimize(nll, r.x, method='Powell')
    p = r.x
    return dict(mu=p[0], b=p[1:3], tau=np.exp(p[3]), sig=np.exp(p[4]))


def post(g, H, xbev):
    y = g['y'].to_numpy() - g[XM].to_numpy() @ H['b']
    w = 1 / (g['v'].to_numpy() + H['sig'] ** 2); prec = 1 / H['tau'] ** 2 + w.sum()
    return (H['mu'] / H['tau'] ** 2 + (w * y).sum()) / prec + H['b'][0] * xbev


def naive(g):
    w = 1 / g['v'].to_numpy()
    return (w * g['y'].to_numpy()).sum() / w.sum()


R1 = A.drop_duplicates(['agent', 'r_pmid', 'r_label'])[['agent', 'r_pmid', 'r_year', 'r_label', 'r_pfs6', 'r_n']].copy()
R1['drug'] = R1['agent'].astype(str).str.lower().str.strip(); R1['source'] = 'arm extraction'
R1['x_bev'] = R1['r_label'].astype(str).str.lower().str.contains('bevacizumab').astype(float)
RF = {j['doc_id']: j['final'] for j in rj(P23 + 'llm_rand_final.jsonl') + rj('epmc/llm_rand_final.jsonl')}
XR = {j['doc_id']: (j['parsed'] or {}) for j in rj('extra/extra_rand.jsonl')}
years = {}
for fn in (P23 + 'docs.jsonl', 'epmc/docs.jsonl'):
    for d in rj(fn):
        try:
            years[d['doc_id']] = float(d.get('year'))
        except (TypeError, ValueError):
            pass
drugs = sorted({d for d in T['drug'] if isinstance(d, str) and d not in ('nan', '')}, key=lambda s: (-len(s), s))   # longest first; ties in fixed order
BACK = {'bevacizumab', 'lomustine', 'temozolomide', 'carmustine', 'irinotecan'}
rows = []
for did, f in RF.items():
    if str(f.get('setting', '')).lower() != 'recurrent' or str(f.get('is_randomized', '')).lower() != 'true' or did not in XR:
        continue
    x = XR[did]
    p6 = fnum(x.get('pfs6_experimental')); mp = fnum(x.get('median_pfs_experimental'))
    if not np.isfinite(p6) and np.isfinite(mp) and mp > 0:
        p6 = 100 * 0.5 ** (6 / mp)
    if not (np.isfinite(p6) and 0 < p6 < 100):
        continue
    ag = [str(a).lower().strip() for a in (f.get('experimental_agents') or [])]
    pm_ = str(did).split('_', 1)[-1]
    if not keep_report(pm_):          # hand-verified linkage corrections (../phase23/link_exclusions.py)
        continue
    ag = sorted(drop_agents(pm_, ag))
    hit = next((dr for dr in drugs if dr not in BACK and any(dr == a or (len(dr) > 4 and dr in a) for a in ag)), None)
    if hit is None:
        continue
    nr = fnum(f.get('n_randomized'))
    rows.append(dict(drug=hit, r_pmid=did.split('_', 1)[1], r_year=years.get(did), r_label='|'.join(ag), r_pfs6=p6,
                     r_n=nr / 2 if np.isfinite(nr) else np.nan, x_bev=float('bevacizumab' in ag), source='survival fields'))
R2 = pd.DataFrame(rows, columns=['drug', 'r_pmid', 'r_year', 'r_label', 'r_pfs6', 'r_n', 'x_bev', 'source'])
R = pd.concat([R1[['drug', 'r_pmid', 'r_year', 'r_label', 'r_pfs6', 'r_n', 'x_bev', 'source']], R2], ignore_index=True)
R['r_pmid'] = R['r_pmid'].astype(str).str.replace(r'\.0$', '', regex=True)
R = R[R['drug'].isin(set(T['drug']))].drop_duplicates(['drug', 'r_pmid', 'x_bev']).reset_index(drop=True)
R['r_n'] = num(R['r_n']); R['r_year'] = num(R['r_year']); R['r_pfs6'] = num(R['r_pfs6'])
R['ry'], R['rv'] = logit_obs(R['r_pfs6'].to_numpy(float), R['r_n'].to_numpy(float))
R['go15'] = R['drug'].map(T.groupby('drug')['pfs6'].max() >= 15)
H = fit(T)


def predict(Rs, H, Tfit):
    G = {d: g for d, g in Tfit.groupby('drug')}
    pm, pn = [], []
    for _, r in Rs.iterrows():
        g = G.get(r['drug'])
        pm.append(np.nan if g is None else post(g, H, r['x_bev'])); pn.append(np.nan if g is None else naive(g))
    return np.array(pm), np.array(pn)


def metrics(Rs, pm, pn, B=2000):
    ok = np.isfinite(pm)
    Rs, pm, pn = Rs[ok].reset_index(drop=True), pm[ok], pn[ok]
    obs = Rs['r_pfs6'].to_numpy(float)
    e_c, e_n = 100 * ex(pm) - obs, 100 * ex(pn) - obs
    rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
    dr = Rs['drug'].to_numpy(); drugs_ = np.unique(dr)
    diffs, slopes = [], []
    for _ in range(B):
        idx = np.concatenate([np.flatnonzero(dr == d) for d in rng.choice(drugs_, len(drugs_))])
        diffs.append(rm(e_n[idx]) - rm(e_c[idx]))
        if np.ptp(pm[idx]) > 1e-6:
            slopes.append(np.polyfit(pm[idx], Rs['ry'].to_numpy()[idx], 1)[0])
    sl, ic = np.polyfit(pm, Rs['ry'].to_numpy(), 1)
    q = lambda a: [round(float(np.percentile(a, 2.5)), 2), round(float(np.percentile(a, 97.5)), 2)]
    return dict(arms=int(len(Rs)), drugs=int(len(drugs_)), rmse_corrected=round(rm(e_c), 2), rmse_raw=round(rm(e_n), 2),
                rmse_difference=round(rm(e_n) - rm(e_c), 2), rmse_difference_ci95=q(diffs),
                mean_error_corrected=round(float(e_c.mean()), 2), mean_error_raw=round(float(e_n.mean()), 2),
                calibration_slope=round(float(sl), 2), calibration_slope_ci95=q(slopes) if slopes else None, calibration_intercept=round(float(ic), 2))


val = {}
pm, pn = predict(R, H, T)
src = R.source.to_numpy()
val['all arms'] = metrics(R, pm, pn)
val['original arms (arm extraction)'] = metrics(R[src == 'arm extraction'].reset_index(drop=True), pm[src == 'arm extraction'], pn[src == 'arm extraction'])
if (src != 'arm extraction').sum() >= 3:
    val['added arms only'] = metrics(R[src != 'arm extraction'].reset_index(drop=True), pm[src != 'arm extraction'], pn[src != 'arm extraction'])
go = R['go15'].fillna(False).to_numpy(bool)
val['go drugs, all arms'] = metrics(R[go].reset_index(drop=True), pm[go], pn[go])
for cut in (2010, 2013, 2016, 2019):
    Tp = T[T['year'] < cut]
    te = (R['r_year'] >= cut).to_numpy()
    if te.sum() >= 3 and len(Tp) > 20:
        Hp = fit(Tp)
        a_, b_ = predict(R[te].reset_index(drop=True), Hp, Tp)
        if np.isfinite(a_).sum() >= 3:
            val[f'temporal, fitted before {cut}'] = dict(phase2_trials=int(len(Tp)), **metrics(R[te].reset_index(drop=True), a_, b_))
out['selection_validation'] = dict(hyper=dict(mu=float(H['mu']), beta_bev=float(H['b'][0]), beta_mixed=float(H['b'][1]), tau=float(H['tau']), sigma=float(H['sig'])),
                                   arms_total=int(len(R)), arms_added=int((src != 'arm extraction').sum()), results=val,
                                   note='hyperparameters from phase II trials only; randomised outcomes are not used in fitting, so every arm is out of sample')
R.to_csv('validation_arms.csv', index=False)
print('B', json.dumps(val)[:1500], flush=True)

# ---------- C. populations ----------
T['pop'] = np.where(T['x_mixed'] == 1, 'mixed high-grade glioma', 'recurrent glioblastoma')
L = pd.read_csv(P23 + 'linkage_table.csv')
L['drug'] = L['drug'].astype(str).str.lower()
L['succ'] = L['success credited to drug'].astype(str).eq('True')
pops = {}
for pop, g in T.groupby('pop'):
    # go drugs counted per agent (a combination trial counts for each investigational agent), as in the headline counts
    go_d = set().union(set(), *[{x.strip() for x in str(s).split('|') if x.strip() and x.strip() != 'nan'} for s in g[g['pfs6'] >= 15]['drug']])
    lr = L[L['drug'].isin(go_d) & (L['setting'].astype(str).str.lower() == 'recurrent')]
    Hg = fit(g) if g['drug'].nunique() > 10 else None
    Rg = R[R['drug'].isin(set(g['drug']))].reset_index(drop=True)
    vg = None
    if Hg is not None and len(Rg) >= 3:
        a_, b_ = predict(Rg, Hg, g)
        if np.isfinite(a_).sum() >= 3:
            vg = metrics(Rg, a_, b_, B=1000)
    # arm pairs belong to the population of their own phase II trial
    pm_g = set(pd.to_numeric(g['pmid'], errors='coerce').dropna().astype('int64'))
    sel = A.go15 & pd.to_numeric(A.p2_pmid, errors='coerce').isin(pm_g)
    pops[pop] = dict(trials=int(len(g)), drugs=int(g['drug'].nunique()), median_pfs6=float(g['pfs6'].median()),
                     go15_drugs=len(go_d), go15_tested_recurrent=int(lr['drug'].nunique()), go15_success_recurrent=int(lr[lr.succ]['drug'].nunique()),
                     pairs_ratio_go15=gm_ratio(A[sel], B=2000) if sel.sum() >= 3 else None,
                     selection_model=vg, tau=float(Hg['tau']) if Hg else None, sigma=float(Hg['sig']) if Hg else None)
out['populations'] = pops
print('C', json.dumps(pops)[:1200], flush=True)

# ---------- D. MU-Glioma-Post automated reader ----------
try:
    X = pd.read_excel('../cohort2/raw/MU-Glioma-Post/MU-Glioma-Post_ClinicalData-July2025.xlsx', sheet_name='MU Glioma Post')
    X.columns = [str(c).strip() for c in X.columns]
    mri_cols = [c for c in X.columns if c.startswith('Number of Days from Diagnosis to') and 'MRI' in c]
    E = pd.read_excel('../cohort2/raw/MU-Glioma-Post/MU-Glioma-Post_Segmentation_Volumes.xlsx', sheet_name='Enhancing Tumor Core (Label3)')
    E['pid'] = E['Patient ID'].astype(str)
    idcol = 'Patient_ID' if 'Patient_ID' in X.columns else 'Patient ID'
    recs = []
    for _, r in X.iterrows():
        dx = str(r.get('Primary Diagnosis', '')).upper()
        if 'GBM' not in dx and 'GLIOBLASTOMA' not in dx:
            continue
        pid = str(r[idcol])
        days = num(pd.Series([r[c] for c in mri_cols])).dropna().to_numpy(float)
        days = np.sort(days[days > 0])
        vols = E[E.pid == pid]['Volume (mm^3)'].to_numpy(float) / 1000
        if len(days) < 2 or len(vols) != len(days):
            continue
        w = days / 7
        P = num(pd.Series([r.get('Number of days from Diagnosis to date of First Progression')]))[0]
        prog = (num(pd.Series([r.get('Progression')]))[0] == 1) and np.isfinite(P)
        dth = num(pd.Series([r.get('Number of days from Diagnosis to death (Days)')]))[0]
        nad, call = vols[0], None
        for i in range(1, len(vols)):
            if vols[i] - nad >= 1.0 and vols[i] >= 1.4 * nad:
                call = i
                break
            nad = min(nad, vols[i])

        def rec(t_ev):
            if t_ev is not None:
                return t_ev, 1
            if np.isfinite(dth) and w[-1] <= dth / 7 <= w[-1] + 12:
                return dth / 7, 1
            return w[-1], 0
        ra_ = rec(w[call] if call is not None else None)
        rr_ = rec(P / 7 if prog and P / 7 <= w[-1] + 1 else None)
        recs.append(dict(pid=pid, auto_t=ra_[0], auto_e=ra_[1], rec_t=rr_[0], rec_e=rr_[1]))
    M = pd.DataFrame(recs)

    def km_at(t, e, x):
        t, e = np.asarray(t, float), np.asarray(e, int)
        s = 1.0
        for ti in np.unique(t[e == 1]):
            if ti > x:
                break
            s *= 1 - np.sum((t == ti) & (e == 1)) / np.sum(t >= ti)
        return s
    if len(M) >= 20:
        d0 = km_at(M.auto_t, M.auto_e, 26) - km_at(M.rec_t, M.rec_e, 26)
        bs = []
        for _ in range(2000):
            b = M.iloc[rng.integers(0, len(M), len(M))]
            bs.append(km_at(b.auto_t, b.auto_e, 26) - km_at(b.rec_t, b.rec_e, 26))
        pa, pr = ((M.auto_e == 1) & (M.auto_t <= 26)).to_numpy(), ((M.rec_e == 1) & (M.rec_t <= 26)).to_numpy()
        po = float(np.mean(pa == pr)); pe = pa.mean() * pr.mean() + (1 - pa.mean()) * (1 - pr.mean())
        out['mu_automated_reader'] = dict(patients=int(len(M)), pfs26_recorded=round(100 * km_at(M.rec_t, M.rec_e, 26), 1),
                                          pfs26_automated=round(100 * km_at(M.auto_t, M.auto_e, 26), 1), difference=round(100 * d0, 1),
                                          difference_ci95=[round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)],
                                          event_by_26wk_agreement=round(po, 3), kappa=round(float((po - pe) / (1 - pe)), 3),
                                          note='glioblastoma patients whose enhancing-tumour rows equal their number of MRI dates (row order taken as scan order); recorded progression from the clinical table')
    else:
        out['mu_automated_reader'] = dict(patients=int(len(M)), note='too few patients with aligned volumes')
except Exception as e:  # noqa: BLE001
    out['mu_automated_reader'] = f'not done: {e}'
print('D', out['mu_automated_reader'], flush=True)
json.dump(out, open('robustness_results.json', 'w'), indent=1, default=float)
print('DONE', flush=True)
