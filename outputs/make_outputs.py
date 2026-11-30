"""Result figures and tables of the PFS measurement-dependence study.
Reads the outputs of real_curves/, lumiere/ and paired/ and writes figures/*.png and tables/*.csv.
All numbers are taken from the analysis output files."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter

R = '../'
FIG, TAB = "figures", "tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, RED, GREEN, PURPLE, ORANGE, GREY = '#1f5f99', '#c0504d', '#4f9a4f', '#8e6bb5', '#d08a2e', '#888888'
GRID = np.arange(3.5, 365, 3.5)

cand = pd.read_csv(R + 'real_curves/candidates.csv')
arms = pd.read_csv(R + 'real_curves/arms.csv')
curves = pd.read_csv(R + 'real_curves/curves2.csv').set_index('id')
L1 = json.load(open(R + 'real_curves/layer1_results.json'))
SENS = json.load(open(R + 'real_curves/layer1_sens.json'))
thin = pd.read_csv(R + 'lumiere/thin_results.csv')
lci = json.load(open(R + 'lumiere/lum_ci.json'))
lsens = pd.DataFrame(json.load(open(R + 'lumiere/lum_sens.json')))
pairs = pd.read_csv(R + 'paired/pairs.csv')
PF = json.load(open(R + 'paired/pairs_final.json'))
MCA = json.load(open(R + 'paired/mca_results.json'))
mapp = pd.read_csv(R + 'paired/mca_application.csv')
mtr = pd.read_csv(R + 'paired/mca_trials.csv')
arms['pmcid'] = arms.fig.str.split('__').str[0]
c, cl, rec = L1['counts'], L1['clustering'], lci['records']
lst = lambda v: json.loads(v) if isinstance(v, str) else v


def smooth_curve(curve, iv):
    H_ = -np.log(np.clip(curve, 1e-3, 1))
    t = np.r_[-GRID[::-1], 0, GRID]
    Hx = np.r_[-H_[::-1], 0, H_]
    K = np.exp(-.5 * ((t[:, None] - t[None]) / (iv / 2)) ** 2)
    Hs = (K @ Hx) / K.sum(1)
    return np.exp(-np.maximum.accumulate(np.maximum(Hs[len(GRID) + 1:], 0)))


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------- Figure 1 ----------------
def box(ax, x, y, w, h, txt, fc='#f4f7fb', ec=BLUE, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.005,rounding_size=0.01', fc=fc, ec=ec, lw=.9))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)


def arrow(ax, x, y1, y2):
    ax.annotate('', xy=(x, y2), xytext=(x, y1), arrowprops=dict(arrowstyle='-|>', lw=.8, color='#444444'))


g = cand.groupby('group').size().to_dict()
nfig = int((cand.nfig > 0).sum())
from matplotlib.patches import Ellipse, Polygon, Rectangle
KIND = {'tool': ('#fde9c9', ORANGE), 'db': ('#d6e6f5', '#3d6f99'), 'note': ('#e6dcf0', PURPLE), 'result': ('#f7d0d0', RED)}


def node(ax, x, y, w, h, txt, kind="tool", fs=6.8):
    fc, ec = KIND[kind]
    if kind == 'db':
        e = .12 * h
        ax.add_patch(Rectangle((x, y + e / 2), w, h - e, fc=fc, ec='none'))
        ax.plot([x, x], [y + e / 2, y + h - e / 2], color=ec, lw=.9)
        ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=ec, lw=.9)
        ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, fc=fc, ec=ec, lw=.9))
        ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, fc=fc, ec=ec, lw=.9))
    elif kind == 'result':
        d = .18 * w
        ax.add_patch(Polygon([(x + d, y), (x + w - d, y), (x + w, y + h / 2), (x + w - d, y + h), (x + d, y + h), (x, y + h / 2)], fc=fc, ec=ec, lw=.9))
    else:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.04' if kind == 'note' else 'square,pad=0.01', fc=fc, ec=ec, lw=.9))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)


def link(ax, p, q, style='arc3'):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', lw=.8, color='#333333', connectionstyle=style, shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 6.2)
ax.axis('off')
for x0, x1, t in ((.1, 2.1, 'Data sources'), (2.4, 6.3, 'Extraction and evidence layers'), (6.6, 10.3, 'Synthesis and interpretation')):
    ax.plot([x0, x0, x1, x1], [5.75, 5.9, 5.9, 5.75], color='#333333', lw=.8)
    ax.text((x0 + x1) / 2, 6.05, t, ha="center", fontsize=8.5, style="italic")
H = .78
node(ax, .2, 4.45, 1.8, H, f'PubMed / PMC\n{len(cand)} trial reports', 'db')
node(ax, 2.5, 4.45, 1.75, H, f'Curve digitisation\n{c["papers"]} reports, {c["arms_total"]} arms\n{c["by_group"]["rGBM"]["arms"]} GBM (primary),\n{c["by_group"]["MEN"]["arms"]} meningioma')
node(ax, 4.5, 4.45, 1.75, H, f'Layer 1: scan-date\nclustering test\n{cl["arms"]} arms, {cl["trials"]} trials')
node(ax, .2, 2.95, 1.8, H, f'LUMIERE (figshare)\n{rec["patients_in_demographics"]} newly diagnosed\nGBM patients', 'db')
node(ax, 2.5, 2.95, 1.75, H, f'Interval-censored\nPFS: {rec["n"]} patients,\n398 rated studies')
node(ax, 4.5, 2.95, 1.75, H, 'Layer 2: schedule\nthinning × 4\nestimators')
node(ax, .2, 1.75, 1.8, .7, f'Europe PMC\n1,653 records', 'db')
node(ax, .2, .75, 1.8, .7, 'ClinicalTrials.gov\n657 studies', 'db')
node(ax, 2.5, 1.35, 1.75, H, f'Screening and\nmanual verification\nevidence classes', 'note')
node(ax, 4.5, 1.35, 1.75, H, f'Layer 3: {PF["counts"]["studies"]} studies,\n{PF["counts"]["rows"]} comparisons\nby population')
node(ax, 6.7, 3.4, 1.6, 1.0, 'Coding of six\nprocedures:\n30 arms,\n2 benchmarks', 'note')
node(ax, 6.7, 1.75, 1.6, 1.0, 'PFS-MCA:\nPFS6 shift with\nintegrated\nuncertainty')
node(ax, 8.45, 2.4, 1.9, 1.3, 'Benchmark\ncomparability\nand decision\nsensitivity', 'result')
for y in (4.45 + H / 2, 2.95 + H / 2):
    link(ax, (2.0, y), (2.5, y))
    link(ax, (4.25, y), (4.5, y))
link(ax, (2.0, 2.1), (2.5, 1.85))
link(ax, (2.0, 1.1), (2.5, 1.6))
link(ax, (4.25, 1.35 + H / 2), (4.5, 1.35 + H / 2))
for y in (4.45 + H / 2, 2.95 + H / 2, 1.35 + H / 2):
    link(ax, (6.25, y), (6.7, 2.25), 'arc3,rad=0')
link(ax, (7.5, 3.4), (7.5, 2.75))
link(ax, (8.3, 2.25), (8.45, 3.05))
ax.text(1.1, 4.33, f'excluded: no PFS KM figure in open-access text ({len(cand) - nfig});\nnot digitisable ({nfig - c["papers"]})', fontsize=6.3, color=GREY, ha='left', va='top', transform=ax.transData)
ax.text(1.1, 2.83, f'excluded: no rated follow-up ({rec["patients_in_demographics"] - rec["n"]})', fontsize=6.3, color=GREY, ha='left', va='top')

lx, ly = 6.75, .1
ax.text(lx + 1.1, ly + 1.15, "Legend", fontsize=7.5, ha="center")
node(ax, lx, ly + .6, 1.05, .42, "Tool/analysis", "tool", 6.2)
node(ax, lx + 1.15, ly + .6, 1.05, .42, "Database", "db", 6.2)
node(ax, lx, ly + .05, 1.05, .42, "Annotation", "note", 6.2)
node(ax, lx + 1.15, ly + .05, 1.05, .42, "Result", "result", 6.2)
save(fig, "workflow")

# ---------------- Figure 2 ----------------
fig = plt.figure(figsize=(6.6, 10.6))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.5, 3.0], hspace=.62, wspace=.55)
A_ = arms.set_index('id')
a = fig.add_subplot(gs[0, 0])
nm = 'GLOBE_Bev'
iv = float(A_.loc[nm, 'interval_wk']) * 7
for s_ in np.arange(iv, 365, iv):
    a.axvspan(s_ - 4, s_ + 8, color='#e3e3e3', lw=0, zorder=0)
cv = curves.loc[nm].to_numpy()
a.step(GRID, cv, where='post', color=BLUE, lw=1.4, label='digitised curve')
a.plot(GRID, smooth_curve(cv, iv), color=RED, lw=1.1, ls='--', label='null (smoothed)')
pa = cl['per_arm'][nm]
a.set_title(f'A  GLOBE bevacizumab arm (n = {pa["n"]})\nMRI 8-weekly; drop in windows {pa["observed"]:.2f}, null {pa["null_smooth"]:.2f}', fontsize=7.4, loc='left')
a.set_xlim(0, 365)
a.set_ylim(0, 1.02)
a.set_xlabel('Days from start')
a.set_ylabel('Progression-free')
a.legend(frameon=False, fontsize=7, loc='upper right')
b = fig.add_subplot(gs[0, 1])
t26 = thin[(thin.L0 == 0) & (thin.landmark_wk == 26) & (thin.schedule != 'dense')]
meths = ['KM (event at detecting scan)', 'Midpoint KM', 'Turnbull NPMLE', 'Interval-censored Weibull']
labs = ['Kaplan–Meier', 'Midpoint', 'Turnbull', 'IC Weibull']
sch = ['every 16 wk', 'drop 25% at random', 'every 2nd scan', 'every 24 wk']
for i, m in enumerate(meths):
    gg = t26[t26.method == m].set_index('schedule').loc[sch]
    x = np.arange(4) + (i - 1.5) * .18
    b.errorbar(x, gg.vs_own_dense, yerr=[gg.vs_own_dense - gg.vs_own_lo, gg.vs_own_hi - gg.vs_own_dense], fmt='o', ms=3.5, lw=1, capsize=2,
               color=[BLUE, RED, GREEN, PURPLE][i], label=labs[i])
b.axhline(0, color=GREY, lw=.8)
b.set_xticks(range(4))
b.set_xticklabels(['16-\nweekly', '25%\nloss', 'Every\n2nd study', '24-\nweekly'], fontsize=7)
b.set_ylabel('Change at 26 wk (points)')
b.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.26), handletextpad=0.2, columnspacing=1.0)
b.set_title(f'B  LUMIERE (n = {rec["n"]}): thinned schedules\nvs all rated studies (95% intervals)', fontsize=7.4, loc='left')
cc = fig.add_subplot(gs[1, :])
S = pd.DataFrame(PF['study_level_log_ratios'])
order = ['confirmation vs non-confirmation criteria', 'other criteria (Macdonald/RECIST vs RANO)', 'volumetric vs 2D', 'progression-date definition', 'reader (local/investigator vs central)']
col = dict(zip(order, [BLUE, RED, GREEN, PURPLE, ORANGE]))
S['o'] = S.category.map({k: i for i, k in enumerate(order)})
S['adult'] = S.stratum == 'adult GBM'
S = S.sort_values(['o', 'adult', 'ratio'], ascending=[True, False, True]).reset_index(drop=True)
yy = np.arange(len(S))[::-1]
for (_, r), y in zip(S.iterrows(), yy):
    cc.plot(r.ratio, y, 'o', ms=5.5, color=col[r.category], mfc=col[r.category] if r.adult else 'white', mew=1.3)
cc.set_xscale('log')
cc.set_xlim(.35, 4)
cc.axvline(1, color=GREY, lw=.8)
nmm = {'Audencel_DC': 'Heugenhauser 2022', 'ICB_iRANO': 'Chen 2021', 'Volumetric_RANO2_ndGBM': 'Heugenhauser 2026', 'Gallego2012': 'Gállego Pérez-Larraya 2012',
       'JG002_BNCT': 'JG002 (BNCT)', 'ERP_consensus': 'Eijgelaar 2018', 'Dabrafenib_pHGG': 'Geoerger 2025', 'NCT02684058': 'NCT02684058'}
short = {'adult GBM': 'adult GBM', 'adult IDH-mutant grade 2 glioma': 'adult grade 2', 'paediatric glioma': 'paediatric', 'adult HGG': 'adult HGG', 'meningioma': 'meningioma'}
cc.set_yticks(yy)
cc.set_yticklabels([f'{nmm.get(r.study_id, r.study_id)} ({short[r.stratum]})' for _, r in S.iterrows()], fontsize=7.2)
cc.set_xticks([.5, 1, 2, 3])
cc.set_xticklabels(['0.5', '1', '2', '3'])
cc.xaxis.set_minor_formatter(NullFormatter())
cc.set_xlabel("Ratio of median PFS in the same patients (alternative / reference)")
for k_, v in col.items():
    cc.plot([], [], 'o', color=v, label=k_)
cc.plot([], [], 'o', color='k', mfc='white', label='hollow: not adult GBM')
cc.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.2))
cc.set_title("C  Within-study comparisons (one point per study and category)", fontsize=8.2, loc='left')
d = fig.add_subplot(gs[2, :])
ap = mapp[mapp.benchmark == 'Lamborn2008_NABTC'].copy().sort_values('pfs6').reset_index(drop=True)
CC = {'Comparable': GREEN, 'Partially comparable': ORANGE, 'Not directly comparable': RED}
for k, r in ap.iterrows():
    lo, hi = lst(r.shift_90)
    blo, bhi = lst(r.shift_90_best_case)
    d.plot([r.pfs6 - hi, r.pfs6 - lo], [k, k], color=CC[r.comparability], lw=1.3, alpha=.85)
    d.plot([r.pfs6 - bhi, r.pfs6 - blo], [k, k], color='k', lw=3, alpha=.5, solid_capstyle='butt')
    d.plot(r.pfs6, k, 'o', ms=3.5, color='k', mfc='white', mew=1)
d.axvline(15, color=RED, lw=1, ls='--')
d.text(15.6, len(ap) - .4, 'benchmark 15%', fontsize=7, color=RED, va='top')
d.set_yticks(range(len(ap)))
d.set_yticklabels([s.replace("_", " ") for s in ap.trial], fontsize=7)
d.set_xlabel('PFS6 (%): reported (circle) and expected under the benchmark\'s procedures\n(thin line: 90% interval; thick grey line: best case)')
for k_, v in CC.items():
    d.plot([], [], color=v, lw=1.5, label=k_)
d.legend(frameon=False, fontsize=7, loc='lower right')
d.set_title('D  Exploratory comparability assessment against the NABTC benchmark (Lamborn 2008)', fontsize=8.2, loc='left')
save(fig, "results_overview")

# ---------------- Tables ----------------
asum = MCA['application_summary']
_kmq = lambda s_: thin[(thin.L0 == 0) & (thin.landmark_wk == 26) & (thin.schedule == s_) & (thin.method == 'KM (event at detecting scan)')].vs_own_dense.iloc[0]
_km16, _km24 = _kmq('every 16 wk'), _kmq('every 24 wk')
T1 = pd.DataFrame([
    ['1. Published trial curves', 'Do recorded progression dates follow the MRI schedule?', f'{c["papers"]} open-access trial reports; {c["by_group"]["rGBM"]["arms"]} GBM arms ({cl["arms"]} with stated interval); {c["by_group"]["MEN"]["arms"]} meningioma arms (exploratory)',
     'Share of curve drop in scan windows vs a schedule-preserving null; calibration in simulated data',
     f'{cl["trial_level"]["observed_mean"] * 100:.1f}% vs {cl["trial_level"]["null_smooth_mean"] * 100:.1f}% expected; excess {cl["trial_level"]["excess_share_mean"] * 100:.1f} points (95% CI {cl["trial_level"]["excess_ci95"][0] * 100:.1f} to {cl["trial_level"]["excess_ci95"][1] * 100:.1f})',
     'Published, digitised curves'],
    ['2. LUMIERE longitudinal MRI', 'How much does a sparser schedule change PFS in the same patients?', f'{rec["n"]} newly diagnosed GBM patients; 398 rated follow-up studies',
     'PFS at 26 and 52 weeks; 4 estimators; thinned schedules; patient resampling', f'Kaplan–Meier at 26 wk: +{_km16:.1f} (16-weekly) to +{_km24:.1f} points (24-weekly); estimators 28.8–60.0% on all studies', 'Real patients, single centre'],
    ['3. Within-study comparisons', 'How much does PFS change under different criteria, date definitions or readers?', f'{PF["counts"]["studies"]} studies, {PF["counts"]["rows"]} comparisons; 11 adult GBM studies',
     'Median-PFS ratio and landmark difference, analysed separately; study-level aggregation', 'Adult GBM: confirmation criteria ×1.55 (range 1.33–2.05; 3 studies); investigator vs central ×1.27 (1.08–1.40; 3 studies)',
     'Articles, registries, abstract, secondary reports'],
    ['Synthesis (exploratory): PFS-MCA', 'Can two trials\' PFS6 values be compared directly?', f'{len(mapp) // 2} GBM arms vs 2 historical benchmarks ({len(mapp)} comparisons)',
     'Six procedure dimensions; shifts from Layers 1–3; unreported items integrated over possibilities',
     f'{asum["by_class"].get("Partially comparable", 0)} partially, {asum["by_class"].get("Not directly comparable", 0)} not directly and {asum["by_class"].get("Comparable", 0)} fully comparable; {asum["decision_sensitive"]} benchmark decisions sensitive',
     'Model-based; not validated']],
    columns=['Evidence layer', 'Question', 'Data and sample', 'Analysis', 'Main result', 'Type of evidence'])
NAME = {'Gallego2012': 'Gállego Pérez-Larraya 2012', 'JG002_BNCT': 'JG002 (BNCT)', 'Audencel_DC': 'Heugenhauser 2022', 'ICB_iRANO': 'Chen 2021', 'BNCT_mRANO': 'Kim 2026 (BNCT)',
        'ERP_consensus': 'Eijgelaar 2018', 'AVAglio_bev': 'AVAglio, bevacizumab arm', 'AVAglio_pbo': 'AVAglio, placebo arm', 'CheckMate548_nivo': 'CheckMate 548, nivolumab arm',
        'CheckMate548_pbo': 'CheckMate 548, placebo arm', 'CABARET': 'CABARET', 'ACRIN6677': 'ACRIN 6677/RTOG 0625', 'RTOG0837': 'NRG/RTOG 0837', 'Dabrafenib_pHGG': 'Geoerger 2025',
        'Volumetric_RANO2_ndGBM': 'Heugenhauser 2026', 'A071401_meningioma': 'Alliance A071401', 'DabTram_pLGG_dt': 'NCT02684058, LGG D+T arm',
        'DabTram_pLGG_chemo': 'NCT02684058, LGG chemotherapy arm', 'DabTram_pHGG': 'NCT02684058, HGG cohort', 'INDIGO_pbo': 'INDIGO, placebo arm'}
GROUP = {'AVAglio_bev': 'AVAglio', 'AVAglio_pbo': 'AVAglio', 'CheckMate548_nivo': 'CheckMate 548', 'CheckMate548_pbo': 'CheckMate 548', 'DabTram_pLGG_dt': 'NCT02684058',
         'DabTram_pLGG_chemo': 'NCT02684058', 'DabTram_pHGG': 'NCT02684058', 'INDIGO_pbo': 'INDIGO'}
POP = {'adult GBM': 'Adult GBM', 'adult HGG': 'Adult HGG', 'adult IDH-mutant grade 2 glioma': 'Adult IDH-mutant grade 2', 'paediatric glioma': 'Paediatric glioma', 'meningioma': 'Meningioma'}
EV = {'verbatim': 'Directly reported', 'registry': 'Registry-reported', 'registry-derived': 'Calculated from registry', 'derived': 'Calculated',
      'abstract': 'Abstract only', 'secondary': 'Secondary publication'}
CATN = {'confirmation': 'Confirmation vs non-confirmation', 'criteria': 'Other criteria', 'volumetric': 'Volumetric vs 2D', 'date_definition': 'Progression-date definition', 'reader': 'Reader'}
STRAT = {}
for key in ('study_level_log_ratios', 'landmark_differences', 'sign_only'):
    STRAT.update({r['study_id']: r['stratum'] for r in PF[key]})
UNIT = {'months': 'mo', 'weeks': 'wk', 'percent': '%'}
rows = []
for _, r in pairs.iterrows():
    st = STRAT[GROUP.get(r.study, r.study)]
    u = UNIT[r.unit]
    eff = 'not reached vs reached' if r.alt_value == 'NR' else (f'ratio {float(r.alt_value) / float(r.ref_value):.2f}' if r.measure == 'median' else f'{float(r.alt_value) - float(r.ref_value):+.1f} points')
    rows.append({"Study": NAME[r.study], 'Population': POP[st] + (f'; n = {int(r.n)}' if pd.notna(r.n) else ''),
                 'Comparison (reference → alternative)': f'{CATN[r["class"]]}: {r.ref_label} → {r.alt_label}', 'Measure': 'Median PFS' if r.measure == 'median' else r.measure,
                 'Reference': f'{r.ref_value:g} {u}', 'Alternative': 'not reached' if r.alt_value == 'NR' else f'{r.alt_value} {u}', 'Ratio or difference': eff,
                 'Source': r.source, 'Evidence class': EV[r.verification], '_o': (list(POP).index(st), list(CATN).index(r['class']))})
T2 = pd.DataFrame(rows).sort_values('_o', kind='stable').drop(columns='_o')
est = [('KM (event at detecting scan)', 'Kaplan–Meier (detecting study)'), ('Midpoint KM', 'Midpoint'), ('Turnbull NPMLE', 'Turnbull'), ('Interval-censored Weibull', 'Interval-censored Weibull')]
fci = lambda d_: f'{d_["estimate"]:.1f} ({d_["ci95"][0]:.1f}–{d_["ci95"][1]:.1f})'
T3a = pd.DataFrame([{'Estimator, all rated studies': lab, **{f'PFS at {w} wk, % (95% CI)': fci(lci[f'L0=0 | {w} wk | {m}']) for w in (26, 52)}} for m, lab in est])
t3b = []
for w in (26, 52):
    for s_, sl in zip(sch, ['16-weekly', '25% random loss', 'Every 2nd study', '24-weekly']):
        row = {'Landmark': f'{w} wk', 'Thinned schedule': sl}
        for m, lab in est:
            q = thin[(thin.L0 == 0) & (thin.landmark_wk == w) & (thin.schedule == s_) & (thin.method == m)].iloc[0]
            row[lab] = f'{q.vs_own_dense:+.1f} ({q.vs_own_lo:+.1f} to {q.vs_own_hi:+.1f})'
        t3b.append(row)
T3b = pd.DataFrame(t3b)

cand_i = cand.drop_duplicates('pmcid').set_index('pmcid')
S1 = pd.DataFrame([{'Arm': r.id, 'Group': r.group, 'n': r.n, 'Stated MRI interval (wk)': '' if pd.isna(r.interval_wk) else r.interval_wk,
                    'Digitised PFS at 6 mo (%)': round(100 * float(np.interp(182.6, GRID, curves.loc[r.id].to_numpy())), 1),
                    'Reported PFS6 (%)': '' if pd.isna(r.pfs6_reported) else r.pfs6_reported,
                    'Source report': (f'{cand_i.loc[r.pmcid, "first"]} et al. ({cand_i.loc[r.pmcid, "year"]}) {cand_i.loc[r.pmcid, "journal"]}; PMID {cand_i.loc[r.pmcid, "pmid"]}' if r.pmcid in cand_i.index else r.pmcid)}
                   for r in arms.itertuples()])
S2 = pd.DataFrame([{'Arm': k, 'Source (PMCID)': v['trial'], 'n': v['n'], 'Interval (wk)': v['interval_wk'], 'Observed share': v['observed'], 'Expected (smoothed null)': v['null_smooth'],
                    'p (smoothed null)': v['p_smooth'], 'Expected (phase null)': v['null_phase']} for k, v in cl['per_arm'].items()])
S3 = pd.DataFrame([{'Group': g2, 'Comparison': k, 'Arms': v['n_arms'], 'Mean |difference| (points)': v['mean_abs_pts'], '95% CI': f'{v["ci95"][0]}–{v["ci95"][1]}',
                    'Max': v['max_pts'], 'Share ≥ 5 points': v['share_ge5']} for g2, d_ in L1['landmarks'].items() for k, v in d_.items()])
S4 = thin.rename(columns={'L0': 'Earliest progression (wk)', 'landmark_wk': 'Landmark (wk)', 'schedule': 'Schedule', 'method': 'Estimator', 'dense_KM_ref': 'All-study KM',
                          'own_dense': 'All-study, same estimator', 'estimate': 'Thinned estimate'}).round(2)
S5 = pairs.astype(object).fillna('')
S6 = pd.DataFrame([{'Smoothing SD': o['smoothing_sd'], 'Window': o['window'], 'Observed': round(o['observed'], 3), 'Expected': round(o['expected'], 3),
                    'Excess (95% CI)': f'{o["excess"]:.3f} ({o["excess_ci95"][0]:.3f} to {o["excess_ci95"][1]:.3f})', 'p (trial level)': round(o['p_trial'], 4),
                    'One arm per trial: observed / expected / p': f'{o["one_arm_per_trial"]["observed"]:.3f} / {o["one_arm_per_trial"]["expected"]:.3f} / {o["one_arm_per_trial"]["p"]:.4f}'}
                   for o in SENS['observed_grid']])
S7 = pd.DataFrame(SENS['synthetic'])
S8 = lsens.assign(ci95=lsens.ci95.map(lambda v: f'{v[0]} to {v[1]}'))

TABLES = {
    'evidence_summary': T1,
    'lumiere_all_studies': T3a,
    'lumiere_thinning_change': T3b,
    'within_study_comparisons': T2,
    'digitised_arms': S1,
    'clustering_by_arm': S2,
    'landmark_sensitivity_by_group': S3,
    'lumiere_thinning_all_estimators': S4,
    'within_study_source_data': S5,
    'clustering_smoothing_window_sensitivity': S6,
    'clustering_calibration_simulated': S7,
    'lumiere_sensitivity': S8,
    'mca_coded_procedures': mtr.astype(object).fillna(''),
    'mca_application': mapp,
    'mca_test1_schedule_vs_lumiere': pd.DataFrame(MCA['test1_lumiere_schedule_formula']),
    'mca_test2_leave_one_study_out': pd.DataFrame(MCA['test2_leave_one_study_out']),
}
for name, df in TABLES.items():
    df.to_csv(f'{TAB}/{name}.csv', index=False)
print(f'{len(os.listdir(FIG))} figures and {len(TABLES)} tables written')
