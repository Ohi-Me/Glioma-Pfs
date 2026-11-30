"""Revision R3, step 4 (CPU): second and third patient-level cohorts for Layer 2 (public TCIA tables, CC BY 4.0; no images).
1. MU-Glioma-Post: scan-thinning replication of the LUMIERE experiment. Real MRI days from diagnosis (up to 6 per patient) and the
   day of first progression. 'Dense' = progression at its recorded day; thinned schedules keep only part of the real scans and
   progression is detected at the first kept scan on/after the recorded day (else censored at the last kept scan; death within
   12 weeks of the last kept scan is an exact event, as in LUMIERE). KM PFS at 26/39/52 weeks from diagnosis; patient bootstrap.
2. CFB-GBM: confirmation of early progression. Volumetric RANO 2.0 at t1 (~4 months) and t2 (~6 months) vs t0. Share of t1
   progressions not confirmed at t2, overall survival by group, and the progression-free proportion at t2 with vs without
   requiring confirmation (ratio comparable with the Layer 3 confirmation ratio).
Writes cohorts_results.json, mu_thinning.csv."""
import glob
import json

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261203)
out = {}

# ---------------- 1. MU-Glioma-Post ----------------
fx = glob.glob('raw/MU-Glioma-Post/MU-Glioma-Post_ClinicalData*.xlsx')[0]
X = pd.read_excel(fx, sheet_name='MU Glioma Post')
X.columns = [str(c).strip() for c in X.columns]
dic = pd.read_excel(fx, sheet_name='Data Dictionary').astype(str)
out['mu_dictionary_progression'] = dic[dic.apply(lambda r: r.str.contains('rogression|Survival|MRI', case=False).any(), axis=1)].head(30).to_dict('records')
mri_cols = [c for c in X.columns if c.startswith('Number of Days from Diagnosis to') and 'MRI' in c]
P_COL = 'Number of days from Diagnosis to date of First Progression'
D_COL = 'Number of days from Diagnosis to death (Days)'
num = lambda s: pd.to_numeric(s, errors='coerce')
X['prog'] = num(X['Progression']).eq(1)
X['P'] = num(X[P_COL]).fillna(num(X['Time to First Progression (Days)']))
X['death'] = num(X[D_COL])
X['gbm'] = X['Primary Diagnosis'].astype(str).str.upper().str.contains('GBM|GLIOBLASTOMA')
X['type1'] = X['Type of 1st Progression'].astype(str)
pts = {}
for _, r in X.iterrows():
    w = np.sort(num(pd.Series([r[c] for c in mri_cols])).dropna().to_numpy(float)) / 7.0
    w = w[w > 0]
    if len(w) == 0:
        continue
    P = r.P / 7.0 if r.prog and np.isfinite(r.P) else np.nan
    pts[r.Patient_ID] = dict(w=w, P=P, d=r.death / 7.0 if np.isfinite(r.death) else np.nan, gbm=bool(r.gbm), type1=r.type1,
                             match=bool(np.isfinite(P) and np.min(np.abs(w - P)) <= 1.0))
gaps = np.concatenate([np.diff(v['w']) for v in pts.values() if len(v['w']) > 1])
out['mu_facts'] = dict(patients_with_mri=len(pts), gbm=sum(v['gbm'] for v in pts.values()), progressed=int(sum(np.isfinite(v['P']) for v in pts.values())),
                       progression_day_matches_an_mri_within_1wk=int(sum(v['match'] for v in pts.values())),
                       scans_per_patient_median=float(np.median([len(v['w']) for v in pts.values()])),
                       gap_weeks_median=round(float(np.median(gaps)), 1), gap_weeks_iqr=[round(float(x), 1) for x in np.percentile(gaps, [25, 75])],
                       type_of_first_progression_counts=pd.Series([v['type1'] for v in pts.values()]).value_counts().to_dict())


def thin_grid(w, T):
    keep = np.zeros(len(w), bool)
    for g in np.arange(T, w.max() + T, T):
        j = np.flatnonzero((w >= g - 1) & ~keep)
        if len(j) and w[j[0]] < g + T:
            keep[j[0]] = True
    return keep


SCHEMES = {'dense (recorded day)': None, 'every 2nd scan': lambda w: (np.arange(len(w)) % 2) == 1,
           'every 12 wk': lambda w: thin_grid(w, 12), 'every 16 wk': lambda w: thin_grid(w, 16), 'every 24 wk': lambda w: thin_grid(w, 24)}


def rec(v, scheme):
    w, P, d = v['w'], v['P'], v['d']
    if scheme is None:
        if np.isfinite(P):
            return P, 1.
        last = w[-1]
    else:
        k = SCHEMES[scheme](w)
        wk = w[k]
        if len(wk) == 0:
            return 0., 0.
        if np.isfinite(P):
            j = np.flatnonzero(wk >= P - 1.0)
            if len(j):
                return wk[j[0]], 1.
        last = wk[-1]
    if np.isfinite(d) and last <= d <= last + 12:
        return d, 1.
    return last, 0.


def km(t, e, at):
    o = np.lexsort((-e, t))
    t, e = t[o], e[o]
    s, n = 1., len(t)
    for i in range(len(t)):
        if t[i] > at:
            break
        if e[i]:
            s *= 1 - 1 / (n - i)
    return s


rows = []
for cohort, sel in (('all', lambda v: True), ('GBM', lambda v: v['gbm']), ('GBM, progression on an MRI day', lambda v: v['gbm'] and (v['match'] or not np.isfinite(v['P'])))):
    V = [v for v in pts.values() if sel(v)]
    for s in SCHEMES:
        R = np.array([rec(v, None if s.startswith('dense') else s) for v in V])
        for at in (26, 39, 52):
            est = km(R[:, 0], R[:, 1], at)
            base = km(*np.array([rec(v, None) for v in V]).T, at)
            bs = []
            for _ in range(500):
                idx = rng.integers(0, len(V), len(V))
                Vb = [V[i] for i in idx]
                Rb = np.array([rec(v, None if s.startswith('dense') else s) for v in Vb])
                Bb = np.array([rec(v, None) for v in Vb])
                bs.append(km(Rb[:, 0], Rb[:, 1], at) - km(Bb[:, 0], Bb[:, 1], at))
            rows.append(dict(cohort=cohort, n=len(V), scheme=s, week=at, pfs=round(100 * est, 1), dense=round(100 * base, 1),
                             diff_points=round(100 * (est - base), 1), diff_ci95=[round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)],
                             ratio=round(est / base, 3) if base > 0 else None))
T = pd.DataFrame(rows)
T.to_csv('mu_thinning.csv', index=False)
out['mu_thinning'] = T[T.week == 26].to_dict('records')

# ---------------- 2. CFB-GBM confirmation ----------------
fr = sorted(glob.glob('raw/CFB-GBM/CFB-GBM_rano_criteria_v*.tsv'))[-1]
fc = sorted(glob.glob('raw/CFB-GBM/CFB-GBM_clinical_data_v*.tsv'))[-1]
R = pd.read_csv(fr, sep='\t')
C = pd.read_csv(fc, sep='\t')
R = R.merge(C[['id_patient', 'survival (weeks)']], on='id_patient', how='left')
pd_ = lambda s: s.astype(str).str.contains('PD|Progress', case=False)
R['pd1'] = pd_(R.rano_t0_to_t1)
R['has1'] = R.rano_t0_to_t1.notna()
R['has2'] = R.rano_t0_to_t2.notna()
R['pd2'] = pd_(R.rano_t0_to_t2)
R['pd12'] = pd_(R.rano_t1_to_t2)
E = R[R.pd1]
conf = E[E.has2 & (E.pd2 | E.pd12)]
unconf = E[E.has2 & ~(E.pd2 | E.pd12)]
both = R[R.has1 & R.has2]
pf_noconf = 1 - (both.pd1 | both.pd2).mean()
pf_conf = 1 - ((both.pd1 & (both.pd2 | both.pd12)) | (~both.pd1 & both.pd2)).mean()
med = lambda d: float(np.median(d['survival (weeks)'].dropna())) if d['survival (weeks)'].notna().any() else None
out['cfb_confirmation'] = dict(
    rano_file=fr, patients=len(R), with_t1=int(R.has1.sum()), with_t1_and_t2=len(both),
    category_counts_t0_t1=R.rano_t0_to_t1.value_counts().to_dict(), category_counts_t0_t2=R.rano_t0_to_t2.value_counts().to_dict(),
    pd_at_t1=int(R.pd1.sum()), pd_at_t1_with_t2=int((R.pd1 & R.has2).sum()), confirmed_at_t2=len(conf), not_confirmed_at_t2=len(unconf),
    pct_t1_pd_not_confirmed=round(100 * len(unconf) / max(len(conf) + len(unconf), 1), 1),
    progression_free_at_t2_without_confirmation=round(100 * pf_noconf, 1), progression_free_at_t2_with_confirmation=round(100 * pf_conf, 1),
    ratio_with_over_without=round(pf_conf / pf_noconf, 3) if pf_noconf > 0 else None,
    median_os_weeks=dict(confirmed=med(conf), not_confirmed=med(unconf), no_pd_at_t1=med(R[R.has1 & ~R.pd1])),
    note='t0 is the pre-chemoradiation MRI; t1 (~4 months) falls in the pseudoprogression window, where RANO 2.0 requires confirmation')
json.dump(out, open('cohorts_results.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
print('ALL DONE')
