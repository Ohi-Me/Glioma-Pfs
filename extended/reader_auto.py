"""Automated volumetric reader vs expert RANO in LUMIERE (patient level), plus MU-Glioma-Post volume inventory.
Same patients, same scans: only the way progression is called differs.
Automated reader = deep-learning segmentation volumes (DeepBraTumIA, public LUMIERE features) + volumetric RANO 2.0-type rules.
Outputs: reader_auto_results.json, reader_auto_patients.csv"""
import json
import re

import numpy as np
import pandas as pd

D = '../lumiere/data/'
rng = np.random.default_rng(20261204)
out = {}

# ---------- expert ratings ----------
R = pd.read_csv(D + 'LUMIERE-ExpertRating-v202211.csv')
R.columns = ['pt', 'tp', 'lt3', 'nonmeas', 'rating', 'why']
R['rating'] = R['rating'].astype(str).str.strip()
R['wk'] = R['tp'].map(lambda s: int(re.match(r'week-(\d+)', s).group(1)))

# ---------- segmentation volumes (enhancing, edema, necrosis), one row per patient/timepoint ----------
import os
TOOL = os.environ.get('SEG_TOOL', 'deepbratumia')
SFX = '' if TOOL == 'deepbratumia' else '_' + TOOL
F = pd.read_csv(D + f'LUMIERE-pyradiomics-{TOOL}-features.csv',
                usecols=['Patient', 'Time point', 'Label name', 'Sequence', 'original_shape_VoxelVolume'])
F = F[F['Sequence'] == 'CT1']
V = F.pivot_table(index=['Patient', 'Time point'], columns='Label name', values='original_shape_VoxelVolume', aggfunc='first').reset_index()
V.columns = ['pt', 'tp'] + [{'Contrast-enhancing': 'ce', 'Edema': 'ed', 'Non-enhancing': 'ed', 'Necrosis': 'nec'}[c] for c in V.columns[2:]]
for c in ('ce', 'ed', 'nec'):
    if c not in V.columns:
        V[c] = 0.0
for c in ('ce', 'ed', 'nec'):
    V[c] = pd.to_numeric(V[c], errors='coerce').fillna(0.0) / 1000.0  # mL (1 mm isotropic atlas space)
out['volume_rows'] = int(len(V))

S = pd.read_csv(D + 'LUMIERE-Demographics_Pathology.csv')
surv = dict(zip(S['Patient'], pd.to_numeric(S['Survival time (weeks)'], errors='coerce')))
DEATH_WIN = 12

# ---------- common scan set: follow-up scans with both an expert rating and a segmentation ----------
M = R.merge(V, on=['pt', 'tp'], how='inner')
post_op = M[M['rating'].isin(['Post-Op', 'Post-Op/PD'])].sort_values(['pt', 'wk']).drop_duplicates('pt', keep='last')
M = M[M['rating'].isin(['PD', 'SD', 'PR', 'CR'])].sort_values(['pt', 'wk']).drop_duplicates(['pt', 'wk'], keep='last')
base0 = dict(zip(post_op['pt'], post_op['ce']))
pts = sorted(set(M['pt']))
out['patients_common'] = len(pts)
out['scans_common'] = int(len(M))
out['patients_with_postop_volume'] = int(sum(p in base0 for p in pts))


def expert_call(g):
    k = np.flatnonzero(g['rating'].to_numpy() == 'PD')
    return k[0] if len(k) else None


def auto_call(g, rel, abs_ml, baseline, confirm, use_edema=False, b0=None):
    """Index of the first scan called progression by the volumetric rule, or None.
    rel: relative increase over nadir (0.40 = +40% volume, RANO 2.0); abs_ml: minimum absolute increase (mL).
    'postop' starts the nadir at the post-operative scan; 'postrt' calls progression only from week 12 on and sets the
    reference from week 12 scans (RANO 2.0 post-radiotherapy baseline); confirm: the next scan must also meet the rule."""
    w = g['wk'].to_numpy(float)
    ce = g['ce'].to_numpy(float)
    ed = g['ed'].to_numpy(float)
    nadir = b0 if (baseline == 'postop' and b0 is not None) else np.inf
    nad_ed = np.inf
    hits = []
    for i in range(len(w)):
        eligible = baseline == 'postop' or w[i] >= 12
        if eligible and np.isfinite(nadir):
            pd_ce = (ce[i] - nadir) >= abs_ml and ce[i] >= nadir * (1 + rel)
            pd_ed = use_edema and np.isfinite(nad_ed) and (ed[i] - nad_ed) >= 5 * abs_ml and ed[i] >= nad_ed * (1 + rel)
            hits.append(bool(pd_ce or pd_ed))
        else:
            hits.append(False)
        if eligible:
            nadir = min(nadir, ce[i])
            nad_ed = min(nad_ed, ed[i])
    hits = np.array(hits)
    for i in np.flatnonzero(hits):
        if not confirm:
            return i
        if i + 1 < len(w) and hits[i + 1]:
            return i
        if i + 1 == len(w):
            d = surv.get(g['pt'].iloc[0], np.nan)
            if np.isfinite(d) and d <= w[i] + DEATH_WIN:  # no later scan: death soon after counts as confirmation
                return i
    return None


def record(g, idx):
    """(time, event) in weeks from surgery."""
    w = g['wk'].to_numpy(float)
    if idx is not None:
        return w[idx], 1
    d = surv.get(g['pt'].iloc[0], np.nan)
    if np.isfinite(d) and w[-1] <= d <= w[-1] + DEATH_WIN:
        return d, 1
    return w[-1], 0


def km(t, e):
    o = np.argsort(t, kind='stable')
    t, e = t[o], e[o]
    s, xs, ss = 1.0, [], []
    for ti in np.unique(t[e == 1]):
        s *= 1 - np.sum((t == ti) & (e == 1)) / np.sum(t >= ti)
        xs.append(ti); ss.append(s)
    return np.array(xs), np.array(ss)


def km_at(t, e, x):
    xs, ss = km(t, e)
    k = np.flatnonzero(xs <= x)
    return ss[k[-1]] if len(k) else 1.0


def km_median(t, e):
    xs, ss = km(t, e)
    k = np.flatnonzero(ss <= 0.5)
    return xs[k[0]] if len(k) else np.nan


G = {p: g.reset_index(drop=True) for p, g in M.groupby('pt')}
ex = {p: record(g, expert_call(g)) for p, g in G.items()}

RULES = {
    'primary: +40% & >=1 mL, post-op nadir, no confirmation': dict(rel=0.40, abs_ml=1.0, baseline='postop', confirm=False),
    'primary + confirmation': dict(rel=0.40, abs_ml=1.0, baseline='postop', confirm=True),
    'post-RT baseline (week >=12), +40% & >=1 mL': dict(rel=0.40, abs_ml=1.0, baseline='postrt', confirm=False),
    'post-RT baseline + confirmation': dict(rel=0.40, abs_ml=1.0, baseline='postrt', confirm=True),
    '+25% & >=1 mL': dict(rel=0.25, abs_ml=1.0, baseline='postop', confirm=False),
    '+73% & >=1 mL': dict(rel=0.73, abs_ml=1.0, baseline='postop', confirm=False),
    '+40% & >=0.5 mL': dict(rel=0.40, abs_ml=0.5, baseline='postop', confirm=False),
    '+40% & >=2 mL': dict(rel=0.40, abs_ml=2.0, baseline='postop', confirm=False),
    '+40% & >=1 mL, enhancing or edema': dict(rel=0.40, abs_ml=1.0, baseline='postop', confirm=False, use_edema=True),
}


def summarise(rec_a, rec_b, P):
    ta = np.array([rec_a[p][0] for p in P]); ea = np.array([rec_a[p][1] for p in P])
    tb = np.array([rec_b[p][0] for p in P]); eb = np.array([rec_b[p][1] for p in P])
    return dict(pfs26_expert=km_at(ta, ea, 26), pfs26_auto=km_at(tb, eb, 26), median_expert=km_median(ta, ea), median_auto=km_median(tb, eb))


ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
rows, res = [], {}
P_arr = np.array(pts)
for name, kw in RULES.items():
    calls = {p: auto_call(g, b0=base0.get(p), **kw) for p, g in G.items()}
    au = {p: record(G[p], calls[p]) for p in pts}
    base = summarise(ex, au, pts)
    ce_ex = np.array([expert_call(G[p]) is not None for p in pts])
    ce_au = np.array([calls[p] is not None for p in pts])
    po = float(np.mean(ce_ex == ce_au))
    pe = ce_ex.mean() * ce_au.mean() + (1 - ce_ex.mean()) * (1 - ce_au.mean())
    both = [p for p in pts if expert_call(G[p]) is not None and calls[p] is not None]
    diff = np.array([au[p][0] - ex[p][0] for p in both])
    boots = []
    for _ in range(2000):
        s = summarise(ex, au, list(rng.choice(P_arr, len(P_arr), replace=True)))
        boots.append([s['pfs26_auto'] - s['pfs26_expert'], s['median_auto'] / s['median_expert']])
    boots = np.array(boots, float)
    res[name] = dict(
        n=len(pts), pfs26_expert=round(100 * base['pfs26_expert'], 1), pfs26_auto=round(100 * base['pfs26_auto'], 1),
        pfs26_diff_points=round(100 * (base['pfs26_auto'] - base['pfs26_expert']), 1), pfs26_diff_ci=[round(100 * x, 1) for x in ci(boots[:, 0])],
        median_expert_wk=float(base['median_expert']), median_auto_wk=float(base['median_auto']),
        median_ratio=round(float(base['median_auto'] / base['median_expert']), 3), median_ratio_ci=[round(x, 3) for x in ci(boots[:, 1])],
        pd_called_expert=int(ce_ex.sum()), pd_called_auto=int(ce_au.sum()), agreement=round(po, 3),
        kappa=round(float((po - pe) / (1 - pe)), 3) if pe < 1 else None,
        both_called=len(both), date_diff_wk_median=float(np.median(diff)) if len(diff) else None,
        date_diff_wk_iqr=[float(x) for x in np.percentile(diff, [25, 75])] if len(diff) else None,
        auto_earlier=int((diff < 0).sum()), same_scan=int((diff == 0).sum()), auto_later=int((diff > 0).sum()))
    print(name, json.dumps(res[name]), flush=True)
    if name.startswith('primary: '):
        for p in pts:
            rows.append(dict(patient=p, expert_wk=ex[p][0], expert_event=ex[p][1], auto_wk=au[p][0], auto_event=au[p][1],
                             scans=len(G[p]), postop_ce_ml=base0.get(p),
                             ce_at_expert_pd=float(G[p]['ce'].iloc[expert_call(G[p])]) if expert_call(G[p]) is not None else None))
out['rules'] = res

# rationale of expert first PD (to explain disagreements: T2/FLAIR, new lesion, non-measurable)
why = M[M['rating'] == 'PD'].groupby('pt').first()['why'].astype(str)
out['expert_first_pd_rationale_examples'] = why.value_counts().head(25).to_dict()
pd.DataFrame(rows).to_csv(f'reader_auto_patients{SFX}.csv', index=False)

# ---------- MU-Glioma-Post: inventory of segmentation volumes (is a longitudinal reader analysis possible?) ----------
try:
    xl = pd.ExcelFile('../cohort2/raw/MU-Glioma-Post/MU-Glioma-Post_Segmentation_Volumes.xlsx')
    inv = {}
    for sh in xl.sheet_names:
        d = xl.parse(sh)
        idc = [c for c in d.columns if 'Patient' in str(c)]
        inv[sh] = dict(rows=int(len(d)), columns=[str(c) for c in d.columns][:8],
                       patients=int(d[idc[0]].nunique()) if idc else None,
                       first_ids=[str(x) for x in d[idc[0]].head(8)] if idc else None)
    out['mu_volume_inventory'] = inv
except Exception as e:  # noqa: BLE001
    out['mu_volume_inventory'] = f'not readable: {e}'

json.dump(out, open(f'reader_auto_results{SFX}.json', 'w'), indent=1, default=float)
print('DONE', flush=True)
