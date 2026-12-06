# Glioma-Pfs: PFS6-based go decisions in recurrent glioblastoma

By Rohit Kumar

Code, extracted data, records and results for the study **"PFS6-Based Go Decisions in Recurrent Glioblastoma: Assessment Procedures, Selection Effects and Contemporary Benchmarks"**.

## Overview
New treatments for recurrent glioblastoma are usually screened in single-arm phase II trials. A drug moves forward when its six-month progression-free survival (PFS6) exceeds a historical benchmark, most often 15% (North American Brain Tumor Consortium) or 9% (North Central Cancer Treatment Group). Drugs that pass this screen rarely succeed in randomised trials.

This study examines three factors that shape these go decisions, using only public data:
1. **Assessment procedures.** Progression is recorded at scheduled MRI, judged under a chosen set of criteria, with or without confirmation, and read locally or centrally.
2. **Selection.** Drugs advance because their phase II result was high.
3. **Benchmarks.** The bar may not match the control treatment of a later randomised trial.

The study links digitised trial curves, three patient cohorts, within-study comparisons, 128 single-arm phase II trials, the later randomised trials of the same drugs and contemporary control arms. It adds a selection correction for phase II PFS6 with an interactive calculator, reference PFS curves for control arms, automated-reader comparisons, a second database, a second extraction model and risk-of-bias items. An exploratory decision model compares alternative go rules.

## Study design
| Part | Folder | Question | Data |
|---|---|---|---|
| Published trial curves | `real_curves/` | Do recorded progression dates cluster at the protocol MRI times? | Kaplan–Meier curves digitised from open-access trial reports |
| Schedule thinning, LUMIERE | `lumiere/` | How much does a sparser MRI schedule change PFS in the same patients? | LUMIERE longitudinal MRI ratings |
| Schedule thinning and confirmation, MU-Glioma-Post and CFB-GBM | `cohort2/` | Does the schedule effect replicate, and how often is early progression not confirmed? | Clinical tables from The Cancer Imaging Archive |
| Within-study comparisons | `paired/` | How much does PFS change when the same patients are assessed under different criteria or readers? | Articles, ClinicalTrials.gov results, secondary reports |
| Comparability assessment (PFS-MCA) | `paired/mca.py` | Can a trial's PFS6 be compared directly with a benchmark, given its assessment procedures? | Coded procedures of trial arms and benchmarks |
| Phase II go decisions and randomised trials | `phase23/` | How are phase II trials assessed and reported, and what happened to the drugs that passed the screen? | PubMed, PubMed Central and ClinicalTrials.gov |
| Control arms and decision model | `phase23/` | What do control treatments achieve, and which go rule works better? | Randomised-trial control arms; simulation |
| Automated readers, selection correction, reference curves, extraction reliability, risk of bias, surrogacy | `extended/` | Do automated volumetric readers agree with experts and each other? How much of a phase II PFS6 is the drug, and what will it show in a randomised trial? | LUMIERE segmentation volumes; included phase II and randomised trials; Europe PMC; a second language-model family |
| Result figures and tables | `outputs/` | Summary of the assessment analyses | Output files of the parts above |

## Methods
### Published trial curves
- **Search and digitisation.** PubMed was searched for phase II/III trials in recurrent glioma and meningioma with full text in PubMed Central. Kaplan–Meier figures were digitised on a 3.5-day grid, and digitisation accuracy was checked against the reported PFS6.
- **Statistic.** For arms with a stated MRI interval: the share of the total curve drop over days 0–200 that falls within 4 days before to 8 days after each scheduled follow-up scan.
- **Null models.** The primary null smooths the arm's own cumulative hazard over the scan period and simulates continuously detected events (4,000 simulations per arm); a secondary null shifts the scan grid by a random phase.
- **Uncertainty and calibration.** Trials were resampled (10,000 times). The test was calibrated on synthetic data with known continuous detection, and sensitivity analyses varied the smoothing width and the window.

### Patient cohorts
- **LUMIERE.** 81 newly diagnosed glioblastoma patients with expert RANO ratings. PFS at 26 and 52 weeks under the real schedule and under thinned schedules (16- or 24-weekly grids, every second or third study, random loss of studies), with Kaplan–Meier, midpoint, Turnbull and interval-censored Weibull estimators.
- **MU-Glioma-Post.** 149 glioblastoma patients with the dates of post-treatment MRI and first progression; schedules thinned to 12-, 16- or 24-weekly scans or every second scan.
- **CFB-GBM.** 160 newly diagnosed glioblastoma patients with volumetric RANO 2.0 ratings at about 4 and 6 months; early progressions not confirmed at 6 months were counted.
- Intervals come from resampling patients.

### Within-study comparisons
- **Search.** Europe PMC full texts, ClinicalTrials.gov results and targeted searches were screened for studies that report PFS for the same patients under two assessment methods.
- **Evidence classes.** Each value is classed as directly reported, registry-reported, calculated, abstract-only or secondary publication.
- **Pooling.** In adult glioblastoma, ratios of median PFS were pooled by category with DerSimonian–Laird random effects and Hartung–Knapp intervals, assuming within-study correlations of 0, 0.5 and 0.8, with leave-one-out analyses.

### PFS Measurement Comparability Assessment (PFS-MCA)
- **Purpose.** An exploratory, model-based framework that estimates how much a trial's PFS6 would shift under the benchmark's assessment procedures.
- **Dimensions.** Six: MRI interval, missed assessments, criteria, confirmation, progression-date definition and reader. Unreported procedures are integrated over their possible values (5,000 Monte Carlo draws).

### Phase II go decisions and randomised trials
- **Search (2 December 2026).** PubMed for single-arm phase II trials in recurrent glioblastoma or high-grade glioma reporting PFS6, and for randomised phase II/III glioma trials; ClinicalTrials.gov as a second source.
- **Extraction.** An open-weight language model (Qwen3.8-27B, run locally, deterministic decoding) read each report in two independent passes. Disagreements were re-read in a third pass, and every value is stored with its supporting quotation.
  - Records: `llm_*_pass[ABC].jsonl`, `arms_pass[ABC].jsonl`, `llm_*_final.jsonl`, `arms_final.jsonl` and the pass agreement in `llm_agreement.csv`.
  - Checked by hand: the success claims of all randomised trials labelled successful, and the units of all registry control-arm values.
  - `verification/Verification_Sheet.xlsx` lists every value with its source and quotation for further checking.
- **Linkage.** Drug names were standardised and backbone drugs set aside, so each phase II trial links to later randomised reports of the same investigational drug (`linkage_table.csv`). Every link was then read against the report, and `link_exclusions.py` removes those that are not primary randomised glioma reports (a meningioma trial, three secondary CABARET reports, a pooled retrospective analysis) or in which the drug was not the agent under test (fotemustine as the AVAREG reference arm, hydroxyurea as a backbone in both arms, cyclophosphamide as a vaccine adjuvant); in the validation arms the cediranib backbone of a cediranib plus gefitinib trial is likewise set aside. `verify_extraction.py` checks every supporting quotation and PFS6 value against the source text (`verify_report.json`; needs `docs.jsonl` from `fetch_fulltext.py`).
- **Sample sizes.** `n_check.py` extracts, for every included phase II trial, the size of the group in which PFS6 was estimated (arm, cohort, part, stage or histology subgroup) with a supporting quotation, and compares it with the extracted enrolment (`n_check.csv`; `python n_check.py --compare` builds the table from `n_check_raw.jsonl`). The 53 smaller values were checked by hand; the 44 accepted ones, with reasons, are in `n_overrides.csv`, which `analyse.py` applies.
- **Levels of analysis.** Trial level (reporting of six assessment items), drug level (go at PFS6 ≥ 15%, with 9–30% in sensitivity analyses) and arm level (phase II trial paired with each later randomised experimental arm of the same drug).
- **Control arms.** Published and registry control arms in recurrent glioma, pooled on the logit scale by control treatment and by trial population (glioblastoma only or mixed high-grade glioma), with meta-regression of heterogeneity.
- **Exploratory decision model.** Simulated drugs and phase II trials using the measured assessment effects and the procedures of the full-text trials; four go rules and thresholds of 15–30% compared, with sensitivity analyses for the measurement effects, control PFS6 and active-drug success.

### Automated readers, selection correction and further analyses (`extended/`)
- **Automated volumetric readers.** For 78 LUMIERE patients, progression was called from the published tumour volumes of two segmentation tools (DeepBraTumIA and HD-GLIO-AUTO) with the RANO 2.0 volumetric rule (contrast-enhancing volume up at least 40% and 1 mL from the nadir), on exactly the scans the expert rated; sensitivity rules vary the threshold, minimum change, baseline, confirmation and T2/FLAIR growth.
- **Selection correction.** A two-level empirical-Bayes model of logit PFS6 (trials within drugs; bevacizumab backbone and mixed high-grade glioma population as covariates) fitted to all 128 included phase II trials; it predicts later randomised arms of the same drug. Validation leaves out one drug at a time and fits only earlier trials (before 2013 or 2016); a fully Bayesian version propagates hyperparameter uncertainty. `calculator.html` turns an observed single-arm PFS6 into the expected randomised PFS6.
- **Reference curves.** Weibull curves through each control arm's PFS6 and median PFS, pooled by control type, with an external check against the digitised GLOBE bevacizumab arm.
- **Extraction reliability.** All 466 documents were extracted again, independently, by a second model family (phi-4, same three-pass procedure; `llm2/`), and agreement was summarised by field.
- **Second database.** Europe PMC (including full text) for records not found in PubMed, extracted in one pass (`epmc/`).
- **Risk of bias and survival.** MINORS-type items for phase II trials and RoB 2-type items for randomised trials, with overall survival, pre-filled with supporting quotations (`extra/`); PFS vs overall survival at arm and trial level; small-study effects.
- **Robustness and validation (`robustness.py`, `decision_model_extended.py`).** Derived PFS6 recomputed under Weibull shapes 0.8–1.5; the selection correction validated on 19 randomised arms of 13 drugs (including arms added from the survival fields), in temporal splits (2010–2019) and with drug-level bootstrap intervals and calibration; separate analyses for recurrent glioblastoma and mixed high-grade glioma; an independent automated reader (MU-Glioma-Post volumes vs the clinical record); and the decision model on an extended grid (2–50% of drugs active, odds ratios 1.25–3.0).

## Results
### Assessment procedures and PFS
- **Published curves.**
  - Digitisation: 23 trial reports gave 35 digitised arms. For glioblastoma, the mean absolute error against reported PFS6 was 0.77 points.
  - Clustering: in 17 glioblastoma arms from 10 trials, 41.0% of curve drops fell in scan windows against 25.0% expected, an excess of 15.9 percentage points (95% CI 5.0–27.1). With one arm per trial, the excess was 15.6 points (4.3–27.4).
  - Calibration: false-positive rate 4.1% without censoring and 7.9% with about 30% censoring.
- **LUMIERE.** Kaplan–Meier PFS at 26 weeks rose by 8.9 points (2.7–16.3) with 16-weekly and 25.7 points (16.6–35.4) with 24-weekly assessment.
- **MU-Glioma-Post.** PFS at 26 weeks was 41.7% on the recorded dates. It rose by 12.4 points (5.4–19.2) with 12-weekly, 19.9 (13.0–27.2) with 16-weekly and 33.7 (23.7–42.8) with 24-weekly scans.
- **CFB-GBM.** Of 23 early progressions with a 6-month scan, 4 (17%) were not confirmed. Confirmation moved the 6-month progression-free share from 68.2% to 72.0% (ratio 1.06).
- **Within-study comparisons.** In three trials (AVAglio, CABARET, CheckMate 548; 1,726 patients), investigator reading lengthened median PFS 1.35-fold over central reading (95% CI 1.11–1.64). The ratio was 1.33 (1.03–1.72) at a correlation of 0.5 and 1.30 (0.96–1.77) at 0.8, and leave-one-out values were 1.22–1.37.
- **PFS-MCA.** The schedule term reproduced the LUMIERE thinning results for 4 of 4 schedules. On average, 4.5 of 6 assessment dimensions were unreported in a trial or its benchmark.

### Phase II go decisions and randomised trials
- **Reporting.** 128 single-arm phase II trials were included (42 with full text). Among the full-text reports, 24% stated a confirmation rule, and 2 of 42 stated all six assessment items.
- **Go drugs.** 54 drugs reached PFS6 ≥ 15%. Drugs are counted as single agents (the 54 come from 49 regimens). Of these, 9 were later tested in randomised trials in recurrent disease, and none met its primary endpoint (0 of 9; 95% CI 0–30%); the result was the same at thresholds of 9–30%. By population, 8 had go trials in recurrent glioblastoma and 5 in mixed high-grade glioma (4 in both; `count_checks.py`). Seven of the 9 drugs gave 19 arm-level pairs, and PFS6 fell from a median of 30% to 16% (ratio 0.46, 0.31–0.70).
- **Control arms.** 28 arms with 2,059 patients; pooled PFS6 23.2% (17.0–30.8). In glioblastoma-only trials, bevacizumab-containing controls reached 31.4% and lomustine alone 10.9% (about 2–16% under alternative survival assumptions).
- **Exploratory decision model.** Under the 15% rule, 89% of go decisions were false and expected randomised success was 11%. Procedure-matched assessment with a 20% bar raised expected success to 26%. Higher bars raised success further while stopping more active drugs.

### Automated readers, selection correction and further analyses
- **Automated readers.** On identical scans the expert gave PFS at 26 weeks of 60.8%; the two automated readers gave 87.7% and 58.9% and agreed poorly with each other (κ = 0.21). With confirmation they gave 91.8% and 78.4%.
- **Selection correction.** The drug explained about a quarter of the variation between phase II trials. Leaving out one drug at a time (15 arms), the corrected prediction of randomised PFS6 had an error of 9.6 points against 17.3 for the raw phase II value; the 19-arm validation is under Robustness and validation.
- **Reference curve.** Bevacizumab-containing controls: PFS 61, 33, 16 and 8% at 3, 6, 9 and 12 months; the GLOBE control curve lay inside the 80% band at all four times.
- **Extraction reliability.** The second model reproduced 124 of 128 inclusions, PFS6 within 1 point in 95% and the 15% go class in 99%; agreement was lowest for whether a primary endpoint was met (κ 0.35–0.47), the field checked by hand for successes.
- **Europe PMC.** 348 records not found in PubMed added 13 eligible phase II reports and 18 randomised records in recurrent disease; the one testing a go drug did not meet its endpoint.
- **Risk of bias and survival.** Independent or blinded progression assessment was reported in 10% of phase II trials; allocation concealment in 12% of 66 randomised trials in recurrent disease. Phase II PFS6 was unrelated to trial size (Spearman ρ = 0.07, p = 0.45). Trial-level R² between PFS and overall-survival hazard ratios was 0.48.
- **Robustness and validation.** On 19 randomised arms of 13 drugs the corrected prediction had an error of 11.6 points against 18.3 for the raw value (difference 95% CI 1.2–10.3; calibration slope 0.68, 0.03–1.34, imprecise with so few arms); every temporal split favoured the correction (5.5–12.1 points). It worked in recurrent glioblastoma (7.9 vs 14.8) but made predictions worse in mixed high-grade glioma (29.8 vs 22.6), so it should not be used for mixed populations. A selection-corrected go rule kept 47 of 54 go drugs and would have stopped only 2 of the 9 later failures, so the backtest shows little ability to single out future failures. Under Weibull shapes 0.8–1.5 the PFS6 ratio was 0.57–0.21 and the bevacizumab benchmark 27–33%, while the lomustine benchmark ranged 2–16%. A third automated reader (MU-Glioma-Post) gave PFS at 26 weeks of 45.7% against 38.8% from the clinical record (difference 6.9, 95% CI −5.9 to 19.7; κ = 0.24). Matched assessment beat the 15% rule in all 24 settings of the extended decision grid.

## Conclusions
- Reported PFS in glioblastoma depends on MRI timing, confirmation rules and reader, by amounts comparable to the margins single-arm trials are designed to detect.
- Drugs selected for high phase II PFS6 lost about half of it in randomised trials.
- Benchmarks matched to the intended control, assessment matched to the later randomised trial, and full reporting of six assessment items can make phase II go decisions more reliable.

The decision model and PFS-MCA are exploratory. The cohort values describe the size of the schedule and confirmation mechanisms; they are not recurrent-disease benchmarks.

## Repository structure
```
real_curves/   search, figure download, digitisation, clustering test, calibration and sensitivity
lumiere/       LUMIERE download, schedule thinning, bootstrap intervals and sensitivity
cohort2/       MU-Glioma-Post and CFB-GBM clinical tables: download, schedule thinning, confirmation
paired/        within-study search and screening, comparison data, summaries, PFS-MCA
phase23/       phase II and randomised-trial search, extraction records, drug linkage, arm pairs, control arms, decision model
extended/      automated readers, selection correction and calculator, reference curves, Europe PMC, second-model extraction, risk of bias, surrogacy
verification/  workbook listing every extracted value with its source and supporting quotation
outputs/       make_outputs.py, figures/ (PNG, 300 dpi) and tables/ (CSV)
```

Main data files:
- `real_curves/arms.csv` and `real_curves/curves2.csv`: digitised arms and survival curves.
- `paired/pairs.csv`: within-study comparisons with source and evidence class.
- `cohort2/cohorts_results.json` and `cohort2/mu_thinning.csv`: cohort results.
- `phase23/p23_trials.csv` and `phase23/p23_agents.csv`: included phase II trials and drug-level summary.
- `phase23/linkage_table.csv`: every go drug, its phase II trials and every later randomised report, with outcome and supporting quotation.
- `phase23/arms_pairs.csv`: phase II and later randomised arm pairs.
- `phase23/controls_by_type.csv`: control arms with pooled estimates in `r5_results.json` and `r6_results.json`.
- `phase23/decision_results_ft*.json` and `phase23/r6_threshold_sim.csv`: decision-model results.

## Reproducing the results
Python 3.11 with the packages in `requirements.txt`. Run each script from inside its own folder. Random seeds are fixed.
```
cd real_curves
python layer1.py          # counts, digitisation accuracy, clustering test -> layer1_results.json
python layer1_calib.py    # calibration under each arm's own null -> layer1_calib.json
python layer1_sens.py     # smoothing/window sensitivity; synthetic false-positive and detection rates -> layer1_sens.json

cd ../lumiere
python fetch_lumiere.py   # downloads the LUMIERE tables into data/
python thin.py            # thinning experiment -> thin_results.csv, thin_facts.json
python lum_ci.py          # all-study estimates with bootstrap intervals -> lum_ci.json
python lum_sens.py        # grid tolerance and phase, loss rate and death-rule sensitivity -> lum_sens.json

cd ../cohort2
python fetch_cohorts.py   # MU-Glioma-Post and CFB-GBM clinical tables
python analyse_cohorts.py # schedule thinning and confirmation -> cohorts_results.json

cd ../paired
python pairs_final.py     # study-level summaries and sensitivity -> pairs_final.json
python mca.py             # PFS-MCA -> mca_results.json, mca_application.csv

cd ../phase23             # extraction needs a GPU and the model weights (LLM_MODEL environment variable)
python search.py; python pm.py; python fetch_fulltext.py   # PubMed and PubMed Central retrieval
python llm_extract.py; python arms_extract.py              # two extraction passes and adjudication
python link.py; python analyse.py; python arms_analyse.py  # linkage (with link_exclusions.py), drug- and arm-level analyses
python verify_extraction.py                                # quotation and value checks against the source text
python ctgov_results.py; python bench2.py                  # ClinicalTrials.gov posted results, control arms
python decision_model.py                                   # exploratory decision model (FT_ONLY=1 for full-text procedure shares)
python r5_analyses.py; python r6_analyses.py               # linkage table, control arms by type and population, thresholds

cd ../extended
python reader_auto.py; SEG_TOOL=hdglioauto python reader_auto.py; python tools_compare.py   # automated readers (needs both LUMIERE feature tables)
python winners_curse.py; python strengthen.py              # selection correction, validation, full Bayes, corrected go rule
python refcurves.py; python extras.py                      # reference curves; small-study effects
python epmc_search.py                                      # Europe PMC records not found in PubMed -> epmc/docs.jsonl
python qwen_small.py                                       # main model: Europe PMC records, survival and risk-of-bias fields (GPU)
(cd llm2 && cp ../../phase23/docs.jsonl . && LLM_MODEL=phi-4 LLM_QUANT=fp8 python ../../phase23/llm_extract.py)   # second model (GPU)
python analyse_new.py                                      # agreement, Europe PMC additions, risk of bias, PFS vs overall survival
python robustness.py                                       # survival assumption, wider validation, populations, MU-Glioma-Post reader
python count_checks.py; python examples.py                 # agent-level counts and corrected go rule; worked examples (Table 3)
FT_ONLY=1 OUTER=100 OUT_SUFFIX=_ext python decision_model_extended.py   # extended decision grid

cd ../outputs
python make_outputs.py    # result figures and tables -> figures/, tables/
```
Online databases change over time, so rerunning the searches may return slightly different records. The extracted files included here are the ones analysed.

## Data sources
All data are public and de-identified. Source figures, full texts and cohort tables are not redistributed; the download scripts retrieve them.
- **Trial reports and figures:** PubMed and the PubMed Central open-access subset.
- **LUMIERE:** Suter Y et al. Sci Data 2022;9:768. CC0 licence, https://doi.org/10.6084/m9.figshare.c.5904905
- **MU-Glioma-Post and CFB-GBM:** The Cancer Imaging Archive (clinical tables only).
- **ClinicalTrials.gov:** posted results through the public API (version 2).
- **Europe PMC:** open-access full texts through the public REST API.
- **Historical benchmarks:** Lamborn KR et al. Neuro Oncol 2008;10:162–170 (15%); Ballman KV et al. Neuro Oncol 2007;9:29–38 (9%).

## Licence
Code: MIT (see `LICENSE`). Extracted data tables: CC BY 4.0.
