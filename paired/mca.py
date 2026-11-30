"""PFS Measurement Comparability Assessment (PFS-MCA): exploratory framework and its tests.

Rules (fixed before application):
- Dimensions: MRI interval; missed-assessment rate; progression criteria; confirmation requirement; progression-date definition; reader.
- The shift of trial A relative to comparator B is A's PFS6 minus A's expected PFS6 had B's procedures been used (percentage points),
  sampled by Monte Carlo:
  schedule: slope_A x (gap(I_A) - gap(I_B)); gap(I) = 26 - I * floor(26 / I) weeks, the time from the last protocol scan to the
            26-week landmark; slope_A = decline of A's own curve per week between 18 and 34 weeks (across-arm distribution if no curve);
  missed assessments: slope_A x (m_A I_A - m_B I_B);
  criteria, confirmation, progression-date definition, reader: S6 -> S6 ** (r ** sign), log r uniform over the adult-GBM study-level range
            from the within-study comparisons (range extended to include no effect); sign +1 if A uses the more lenient procedure;
            an unreported procedure is integrated over its possible options (see framework section).
- Margin delta = 5 percentage points; 90% Monte Carlo interval of the shift:
  Comparable: interval within [-delta, +delta]. Not directly comparable: interval entirely beyond +/- delta.
  Partially comparable: otherwise.
Tests: (1) schedule formula vs observed LUMIERE thinning shifts (LUMIERE not used to build it); (2) leave-one-study-out prediction of
within-study ratios; (3) application to digitised GBM arms vs historical benchmarks, compared with the raw PFS6 comparison."""
import csv
import json

import numpy as np
import pandas as pd

rng = np.random.default_rng(91)
DELTA, NMC = 5.0, 5000
GRIDD = np.arange(3.5, 365, 3.5)
PF = json.load(open('pairs_final.json'))
S = pd.DataFrame(PF['study_level_log_ratios'])
ad = S[S.stratum == 'adult GBM']
RANGE = {}
for cat, key in (('confirmation vs non-confirmation criteria', 'confirmation'), ('other criteria (Macdonald/RECIST vs RANO)', 'criteria'),
                 ('progression-date definition', 'date_definition'), ('reader (local/investigator vs central)', 'reader')):
    v = np.log(ad[ad.category == cat].ratio.to_numpy())
    RANGE[key] = (float(min(v.min(), 0.0)), float(max(v.max(), 0.0)))
out = {'ranges_ratio': {k: [round(float(np.exp(a)), 3), round(float(np.exp(b)), 3)] for k, (a, b) in RANGE.items()}}
LENIENT = {'criteria': {'Macdonald': 1, 'RECIST': 1, 'RANO': 0}, 'confirmation': {'yes': 1, 'no': 0},
           'date_definition': {'later or confirmed date': 1, 'first observed': 0}, 'reader': {'investigator': 1, 'central': 0}}


def gap(I):
    return 26 - I * np.floor(26 / I)


def slope_of(curve):
    return 100 * (np.interp(18 * 7, GRIDD, curve) - np.interp(34 * 7, GRIDD, curve)) / 16


curves = {r[0]: np.array(r[1:], float) for r in list(csv.reader(open('../real_curves/curves2.csv')))[1:]}
arms = pd.read_csv('../real_curves/arms.csv')
SLOPES = np.array([slope_of(curves[i]) for i in arms[arms.group == 'rGBM'].id])
out['slope_pts_per_week'] = dict(median=float(np.median(SLOPES)), p10=float(np.percentile(SLOPES, 10)), p90=float(np.percentile(SLOPES, 90)))

# ---------- test 1: schedule formula on LUMIERE ----------
exec(open('../lumiere/thin.py').read().split('# ---------- 4.')[0].replace("D = 'data/'", "D = '../lumiere/data/'"))
dense = build('dense', np.random.default_rng(11))
km26 = est_km(dense, 26)
TR = pd.read_csv('../lumiere/thin_results.csv')
t1 = []
for nm in ("every 16 wk", "every 24 wk", "every 2nd scan", "drop 25% at random"):
    gaps = []
    rng_t = np.random.default_rng(11)
    for pt, (w, r, _) in P.items():
        k = SCHEMES[nm](w, rng_t)
        wk = w[k]
        if (w <= 26).any():
            gaps.append(w[w <= 26].max() - (wk[wk <= 26].max() if (wk <= 26).any() else 0.))
    extra = float(np.mean(gaps))
    pred = 100 * (float(np.mean([est_km(dense, 26 - g_) for g_ in gaps])) - km26)  # average over patients, not over gaps
    q = TR[(TR.L0 == 0) & (TR.landmark_wk == 26) & (TR.schedule == nm) & (TR.method == 'KM (event at detecting scan)')].iloc[0]
    t1.append(dict(schedule=nm, mean_extra_gap_wk=round(extra, 1), predicted_shift=round(pred, 1), observed_shift=round(float(q.vs_denseKM), 1),
                   observed_ci95=[round(float(q.vs_denseKM_lo), 1), round(float(q.vs_denseKM_hi), 1)],
                   predicted_inside_ci=bool(q.vs_denseKM_lo <= pred <= q.vs_denseKM_hi)))
out['test1_lumiere_schedule_formula'] = t1

# ---------- test 2: leave-one-study-out ----------
t2 = []
for cat in ad.category.unique():
    g = ad[ad.category == cat]
    if len(g) < 3:
        continue
    for _, r in g.iterrows():
        rest = np.log(g[g.study_id != r.study_id].ratio.to_numpy())
        lo, hi = min(rest.min(), 0.), max(rest.max(), 0.)
        lr = np.log(r.ratio)
        t2.append(dict(category=cat, study=r.study_id, observed_ratio=round(float(r.ratio), 2), predicted_range=[round(float(np.exp(lo)), 2), round(float(np.exp(hi)), 2)],
                       inside=bool(lo <= lr <= hi), abs_log_error_framework=round(float(abs(lr - (lo + hi) / 2)), 3), abs_log_error_assume_equal=round(float(abs(lr)), 3)))
out['test2_leave_one_study_out'] = t2
out['test2_summary'] = dict(n=len(t2), coverage=float(np.mean([x['inside'] for x in t2])),
                            mean_abs_log_error_framework=float(np.mean([x['abs_log_error_framework'] for x in t2])),
                            mean_abs_log_error_assume_equal=float(np.mean([x['abs_log_error_assume_equal'] for x in t2])))


# ---------- framework ----------
# Unreported procedures are not counted as failures: their uncertainty is integrated by sampling over the possible options
# (categorical: each option equally likely; MRI interval: intervals observed in the source reports; missed-assessment rate: uniform 0-20%,
# an assumption). The class depends only on the 90% interval of the shift; unreported dimensions are counted separately.
INTERVALS = np.array([4.35, 6., 8., 8.7])
OPTIONS = {d: list(v) for d, v in LENIENT.items()}


def draw_cat(val, dim):
    if isinstance(val, str) and val in LENIENT[dim]:
        return np.full(NMC, LENIENT[dim][val]), False
    return rng.integers(0, 2, NMC), True


def shift_samples(A, B, s6, slope_A, best=False):
    """best=True: every unreported procedure is assumed to equal the comparator (best case for comparability)."""
    A, B = dict(A), dict(B)
    if best:
        A = A.copy()
        for c_ in ("interval_wk", "missed_rate", "criteria", "confirmation", "date_definition", "reader"):
            known = (not pd.isna(A[c_])) and not (isinstance(A[c_], str) and c_ in LENIENT and A[c_] not in LENIENT[c_])
            if not known:
                A[c_] = B[c_]
        if pd.isna(A["missed_rate"]) and pd.isna(B["missed_rate"]):
            A["missed_rate"] = B["missed_rate"] = 0.0
        B = B.copy()
        B["missed_rate"] = A["missed_rate"] if pd.isna(B["missed_rate"]) else B["missed_rate"]
        if pd.isna(A["interval_wk"]) and pd.isna(B["interval_wk"]):
            A["interval_wk"] = B["interval_wk"] = 8.0
        for c_ in LENIENT:
            if A[c_] not in LENIENT[c_] and B[c_] not in LENIENT[c_]:
                A[c_] = B[c_] = list(LENIENT[c_])[0]
    tot, unrep = np.zeros(NMC), set()
    sl = np.full(NMC, slope_A) if slope_A is not None else rng.choice(SLOPES, NMC)
    Ia = np.full(NMC, float(A["interval_wk"])) if not pd.isna(A["interval_wk"]) else rng.choice(INTERVALS, NMC)
    Ib = np.full(NMC, float(B["interval_wk"])) if not pd.isna(B["interval_wk"]) else rng.choice(INTERVALS, NMC)
    for X, I in ((A, Ia), (B, Ib)):
        if pd.isna(X["interval_wk"]):
            unrep.add("MRI interval")
        if pd.isna(X["missed_rate"]):
            unrep.add("missed assessments")
    ma = np.full(NMC, float(A["missed_rate"])) if not pd.isna(A["missed_rate"]) else rng.uniform(0, .2, NMC)
    mb = np.full(NMC, float(B["missed_rate"])) if not pd.isna(B["missed_rate"]) else rng.uniform(0, .2, NMC)
    LAST_PARTS.clear()
    LAST_PARTS['schedule'] = sl * (gap(Ia) - gap(Ib))
    LAST_PARTS['missed assessments'] = sl * (ma * Ia - mb * Ib)
    tot += sl * (gap(Ia) - gap(Ib) + ma * Ia - mb * Ib)
    s = np.full(NMC, s6 / 100)
    for dim in ("criteria", "confirmation", "date_definition", "reader"):
        la, ua = draw_cat(A[dim], dim)
        lb, ub = draw_cat(B[dim], dim)
        if ua or ub:
            unrep.add(dim)
        sgn = la - lb
        r = np.exp(rng.uniform(*RANGE[dim], NMC))
        s_new = np.clip(s, 1e-4, 1) ** (r ** sgn)
        LAST_PARTS[dim] = 100 * (s - s_new)
        tot += 100 * (s - s_new)
        s = s_new
    return tot, sorted(unrep)


LAST_PARTS = {}


def classify(tot):
    lo, hi = np.percentile(tot, [5, 95])
    if lo > DELTA or hi < -DELTA:
        return "Not directly comparable", float(lo), float(hi)
    if -DELTA <= lo and hi <= DELTA:
        return "Comparable", float(lo), float(hi)
    return "Partially comparable", float(lo), float(hi)


T = pd.read_csv('mca_trials.csv')
bench = T[T.role == 'benchmark'].set_index('id')
app = []
for _, A in T[T.role == 'trial'].iterrows():
    for bid, B in bench.iterrows():
        s6 = 100 * float(np.interp(182.6, GRIDD, curves[A["arm"]]))
        tot, unq = shift_samples(A, B, s6, slope_of(curves[A["arm"]]))
        cls, lo, hi = classify(tot)
        totb, _ = shift_samples(A, B, s6, slope_of(curves[A["arm"]]), best=True)
        clsb, lob, hib = classify(totb)
        margin = s6 - float(B['pfs6'])
        raw = 'GO' if margin > 0 else 'NO-GO'
        sensitive = bool(hi > margin) if margin > 0 else bool(lo < margin)
        app.append(dict(trial=A['id'], benchmark=bid, pfs6=s6, benchmark_pfs6=float(B['pfs6']), raw_margin=round(margin, 1), raw_decision=raw,
                        shift_90=[round(lo, 1), round(hi, 1)], unreported="; ".join(unq), n_unreported=len(unq), comparability=cls, decision_sensitive=sensitive,
                        shift_90_best_case=[round(lob, 1), round(hib, 1)], comparability_best_case=clsb))
A_ = pd.DataFrame(app)
A_.to_csv('mca_application.csv', index=False)
out['application_summary'] = dict(comparisons=len(A_), by_class=A_.comparability.value_counts().to_dict(),
                                  decision_sensitive=int(A_.decision_sensitive.sum()), raw_GO=int((A_.raw_decision == 'GO').sum()),
                                  sensitive_among_raw_GO=int((A_.decision_sensitive & (A_.raw_decision == 'GO')).sum()),
                                  sensitive_among_raw_NOGO=int((A_.decision_sensitive & (A_.raw_decision == 'NO-GO')).sum()), mean_unreported_dimensions=float(A_.n_unreported.mean()), by_class_best_case=A_.comparability_best_case.value_counts().to_dict())
# decision reversals by benchmark: a raw GO (PFS6 above benchmark) is reversible when the upper 90% bound of the shift exceeds the
# margin (PFS6 under the benchmark's procedures could fall below it); a raw NO-GO when the lower bound is below the (negative) margin
out['reversals_by_benchmark'] = {b: dict(comparisons=len(g), sensitive=int(g.decision_sensitive.sum()),
                                         raw_GO=int((g.raw_decision == 'GO').sum()), sensitive_GO=int((g.decision_sensitive & (g.raw_decision == 'GO')).sum()),
                                         sensitive_NOGO=int((g.decision_sensitive & (g.raw_decision == 'NO-GO')).sum()))
                                 for b, g in A_.groupby('benchmark')}
# worked example: Anlotinib arm vs NABTC benchmark, with each component
Aex = T[T.id == 'Anlotinib'].iloc[0]
Bex = bench.loc['Lamborn2008_NABTC']
s6ex = 100 * float(np.interp(182.6, GRIDD, curves['Anlotinib']))
totex, unqex = shift_samples(Aex, Bex, s6ex, slope_of(curves['Anlotinib']))
q = lambda v: [round(float(np.median(v)), 2), round(float(np.percentile(v, 5)), 2), round(float(np.percentile(v, 95)), 2)]
out['worked_example'] = dict(trial='Anlotinib', benchmark='Lamborn2008_NABTC', reported_pfs6=round(s6ex, 1), benchmark_pfs6=float(Bex['pfs6']),
                             slope_pts_per_week=round(float(slope_of(curves['Anlotinib'])), 2), gap_trial_wk=float(gap(6.)), gap_benchmark_wk=float(gap(8.)),
                             components_median_p5_p95={k: q(v) for k, v in LAST_PARTS.items()}, total_median_p5_p95=q(totex),
                             unreported=unqex, coded_trial={k: str(Aex[k]) for k in ('interval_wk', 'criteria', 'confirmation', 'date_definition', 'reader')},
                             coded_benchmark={k: str(Bex[k]) for k in ('interval_wk', 'criteria', 'confirmation', 'date_definition', 'reader')})
json.dump(out, open('mca_results.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
print(A_.to_string(index=False))
print('ALL DONE')
