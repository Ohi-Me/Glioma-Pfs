"""Within-study comparisons: study-level summaries of PFS under two assessment methods, by population and comparison category.
- population strata: adult GBM (primary); other populations reported separately;
- comparison categories: confirmation vs non-confirmation criteria; other non-confirmation criteria (Macdonald/RECIST vs RANO);
  volumetric vs 2D; progression-date definition; reader (local/investigator vs central/independent);
- median-PFS ratios and absolute landmark differences analysed separately, never pooled;
- study-level dependence: comparisons from one study are averaged on the log scale within study and category first;
  uncertainty from bootstrapping studies (10,000 resamples), reported only when at least 3 studies contribute."""
import json

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
P = pd.read_csv('pairs.csv')
STUDY = {'AVAglio_bev': 'AVAglio', 'AVAglio_pbo': 'AVAglio', 'CheckMate548_nivo': 'CheckMate 548', 'CheckMate548_pbo': 'CheckMate 548',
         'DabTram_pLGG_dt': 'NCT02684058', 'DabTram_pLGG_chemo': 'NCT02684058', 'DabTram_pHGG': 'NCT02684058', 'INDIGO_pbo': 'INDIGO'}
STRATUM = {'Gallego2012': 'adult GBM', 'JG002_BNCT': 'adult GBM', 'Audencel_DC': 'adult GBM', 'ICB_iRANO': 'adult GBM', 'BNCT_mRANO': 'adult HGG',
           'ERP_consensus': 'adult GBM', 'AVAglio': 'adult GBM', 'CheckMate 548': 'adult GBM', 'CABARET': 'adult GBM', 'ACRIN6677': 'adult GBM',
           'RTOG0837': 'adult GBM', 'Dabrafenib_pHGG': 'paediatric glioma', 'Volumetric_RANO2_ndGBM': 'adult GBM', 'A071401_meningioma': 'meningioma',
           'NCT02684058': 'paediatric glioma', 'INDIGO': 'adult IDH-mutant grade 2 glioma'}
CAT = {'confirmation': 'confirmation vs non-confirmation criteria', 'criteria': 'other criteria (Macdonald/RECIST vs RANO)',
       'volumetric': 'volumetric vs 2D', 'date_definition': 'progression-date definition', 'reader': 'reader (local/investigator vs central)'}
P['study_id'] = P.study.map(lambda s: STUDY.get(s, s))
P['stratum'] = P.study_id.map(STRATUM)
P['category'] = P['class'].map(CAT)
assert P.stratum.notna().all(), P[P.stratum.isna()]
out = {'counts': dict(rows=len(P), studies=int(P.study_id.nunique()), studies_by_stratum=P.groupby('stratum').study_id.nunique().to_dict(),
                      quantitative_median_rows=int(((P.measure == 'median') & (P.alt_value != 'NR')).sum()),
                      landmark_rows=int(P.measure.isin(['PFS6', 'PFS12']).sum()), sign_only_rows=int((P.alt_value == 'NR').sum()),
                      by_verification=P.verification.value_counts().to_dict())}

M = P[(P.measure == 'median') & (P.alt_value != 'NR')].copy()
M['lr'] = np.log(M.alt_value.astype(float) / M.ref_value.astype(float))
S = M.groupby(['stratum', 'category', 'study_id']).lr.mean().reset_index()  # study-level


def summ(v):
    d = dict(k_studies=len(v), geo_mean_ratio=round(float(np.exp(v.mean())), 3), min=round(float(np.exp(v.min())), 2), max=round(float(np.exp(v.max())), 2),
             magnitude_ratio=round(float(np.exp(np.sqrt((v ** 2).mean()))), 3))
    if len(v) >= 3:
        b = rng.integers(0, len(v), (10000, len(v)))
        d['geo_mean_ci95'] = [round(float(np.exp(np.percentile(v[b].mean(1), q))), 3) for q in (2.5, 97.5)]
        d['magnitude_ci95'] = [round(float(np.exp(np.percentile(np.sqrt((v[b] ** 2).mean(1)), q))), 3) for q in (2.5, 97.5)]
    else:
        d['ci'] = 'not estimated (<3 studies)'
    return d


tab = {}
for (st, cat), g in S.groupby(['stratum', 'category']):
    tab[f'{st} | {cat}'] = dict(summ(g.lr.to_numpy()), studies=sorted(g.study_id))
out['median_ratio_by_stratum_category'] = tab
out['study_level_log_ratios'] = S.assign(ratio=np.exp(S.lr).round(3)).drop(columns='lr').to_dict('records')

L = P[P.measure.isin(['PFS6', 'PFS12'])].copy()
L['diff_pts'] = L.alt_value.astype(float) - L.ref_value.astype(float)
out['landmark_differences'] = L[['study_id', 'stratum', 'category', 'measure', 'ref_label', 'alt_label', 'ref_value', 'alt_value', 'diff_pts', 'n', 'verification', 'source']].to_dict('records')
out['sign_only'] = P[P.alt_value == 'NR'][['study_id', 'stratum', 'category', 'ref_label', 'alt_label', 'ref_value', 'notes']].to_dict('records')

# exploratory: randomised trials reporting arm medians and HRs under two readers
rct = []
for name, arms, hr_alt, hr_ref in (('AVAglio', ('AVAglio_bev', 'AVAglio_pbo'), .64, .61), ('CheckMate 548', ('CheckMate548_nivo', 'CheckMate548_pbo'), 1.0, 1.1),
                                   ('INDIGO', ('INDIGO_pbo',), .35, .39)):
    med = [float(np.exp(M[M.study == a].lr.iloc[0])) for a in arms]
    rct.append(dict(trial=name, arm_median_ratios=[round(x, 2) for x in med], HR_investigator=hr_alt, HR_central=hr_ref,
                    HR_ratio=round(hr_alt / hr_ref, 3), note='INDIGO vorasidenib-arm investigator median not reached' if name == 'INDIGO' else ''))
out['rct_exploratory'] = rct
# sensitivity: adult GBM summaries using only directly reported, registry or calculated values
Mk = M[~M.verification.isin(['abstract', 'secondary'])]
Sk = Mk.groupby(['stratum', 'category', 'study_id']).lr.mean().reset_index()
out['sensitivity_reported_only'] = {cat: dict(k_studies=len(g), geo_mean_ratio=round(float(np.exp(g.lr.mean())), 3),
                                              min=round(float(np.exp(g.lr.min())), 2), max=round(float(np.exp(g.lr.max())), 2), studies=sorted(g.study_id))
                                    for cat, g in Sk[Sk.stratum == 'adult GBM'].groupby('category')}
json.dump(out, open('pairs_final.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
print('ALL DONE')
