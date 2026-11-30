# Glioma-Pfs: measurement dependence of progression-free survival in glioma trials

By Rohit Kumar

## Overview
Single-arm glioma trials often judge six-month progression-free survival (PFS6) against historical benchmarks: 15% from the North American Brain Tumor Consortium (NABTC) and 9% from the North Central Cancer Treatment Group (NCCTG). Progression is not observed continuously. It is recorded at scheduled MRI, judged under a chosen set of response criteria and read by site investigators or central reviewers.

This project measures how much these three assessment procedures change reported PFS, using only public data:
- the MRI schedule;
- the progression criteria, including confirmation rules and the definition of the progression date;
- the reader.

It then asks what the results imply for comparing a trial's PFS6 with a historical benchmark.

The repository contains the code, the extracted data, the analysis outputs and the result figures and tables.

## What was done
| Part | Folder | Question | Data |
|---|---|---|---|
| Layer 1: published trial curves | `real_curves/` | Do recorded progression dates cluster at the protocol MRI times? | Kaplan–Meier curves digitised from open-access trial reports |
| Layer 2: schedule thinning | `lumiere/` | How much does a sparser MRI schedule change PFS in the same patients? | LUMIERE longitudinal MRI ratings |
| Layer 3: within-study comparisons | `paired/` | How much does PFS change when the same patients are assessed under different criteria, date definitions or readers? | Articles, ClinicalTrials.gov results, secondary reports |
| Comparability assessment (PFS-MCA) | `paired/mca.py` | Can a trial's PFS6 be compared directly with a benchmark, given its assessment procedures? | Coded procedures of 30 trial arms and 2 benchmarks |
| Result figures and tables | `outputs/` | Summary of all parts | Output files of the parts above |

### Layer 1: scan-date clustering in published curves
- **Search and digitisation.** PubMed was searched for phase II/III trials in recurrent glioma and meningioma with full text in PubMed Central. Kaplan–Meier figures were digitised on a 3.5-day grid, and digitisation accuracy was checked against the reported PFS6.
- **Statistic.** For arms with a stated MRI interval: the share of the total curve drop over days 0–200 that falls within 4 days before to 8 days after each scheduled follow-up scan.
- **Null models.** The primary null smooths the arm's own cumulative hazard over the scan period and simulates continuously detected events (4,000 simulations per arm). A secondary null shifts the scan grid by a random phase.
- **Uncertainty.** Trials were resampled (10,000 times).
- **Calibration.** The whole test was applied to synthetic data with known continuous detection to estimate false-positive and detection rates. Sensitivity analyses varied the smoothing width and the window.

### Layer 2: LUMIERE schedule thinning
- **Patients.** 81 newly diagnosed glioblastoma patients with at least one rated post-operative MRI study. Progression was treated as interval-censored between ratings.
- **Endpoints and schedules.** PFS at 26 and 52 weeks under the real schedule and under thinned schedules: 16- or 24-weekly grids, every second or third study, and random loss of 10–40% of studies.
- **Estimators.** Kaplan–Meier at the detecting study, midpoint Kaplan–Meier, Turnbull, and an interval-censored Weibull model.
- **Uncertainty and sensitivity.** Intervals came from resampling patients. Grid tolerance, grid phase and death rules were varied.

### Layer 3: within-study comparisons
- **Search.** Europe PMC full texts, ClinicalTrials.gov results and targeted searches were screened for studies that report PFS for the same patients under two assessment methods.
- **Evidence classes.** Every value was checked against its source and classed as directly reported, registry-reported, calculated, abstract-only or secondary publication.
- **Analysis.** Ratios of median PFS were averaged within study and category so that each study counts once. Adult glioblastoma is the primary population.

### PFS Measurement Comparability Assessment (PFS-MCA)
- **Purpose.** An exploratory, model-based framework. It estimates how much a trial's PFS6 would shift had the benchmark's assessment procedures been used.
- **Dimensions.** Six: MRI interval, missed assessments, criteria, confirmation, progression-date definition and reader.
- **Unreported procedures.** These are integrated over their possible values (5,000 Monte Carlo draws), and a best case is also computed.
- **Classification.** Each trial–benchmark pair is classed as comparable, partially comparable or not directly comparable, using a ±5-point margin on the 90% interval.
- **Tests.** The schedule term was compared with the LUMIERE thinning results, and the Layer 3 ranges were checked by leave-one-study-out prediction.

## Results
### Layer 1: recorded progression follows the MRI schedule
- **Search and digitisation.** Of 143 trial reports, 23 gave digitisable curves: 35 arms, of which 30 are glioblastoma and 5 meningioma.
- **Digitisation accuracy.** For glioblastoma the mean absolute error against the reported PFS6 was 0.77 points, within the 2-point threshold. Meningioma (3.83 points) is treated as exploratory.
- **Clustering.** In 17 glioblastoma arms from 10 trials, 40.7% of curve drops fell in scan windows, against 20.9% expected under the null.
  - Excess: 19.8 percentage points (95% CI 9.8–30.3; p < 0.001 under both nulls).
  - One arm per trial: 19.2 points (8.7–30.6).
- **Calibration.**
  - False-positive rate: 4.1% without censoring and 7.9% with about 30% random censoring.
  - Scan-timed recording was detected in all simulated conditions.

### Layer 2: schedule and estimator effects in the same patients
- **On all rated studies.** PFS at 26 weeks was 60.0% (95% CI 49.1–70.8) by standard Kaplan–Meier and 28.8–44.1% by the interval-aware estimators.
- **Thinned schedules.** Kaplan–Meier PFS at 26 weeks rose by 8.9 points (2.7–16.3) for 16-weekly assessment and by 25.7 points (16.6–35.4) for 24-weekly assessment.
- **Grid placement.** Where the grid started changed the 16-weekly result from 9.4 to 25.9 points.

### Layer 3: same patients, different assessment
- **Studies.** 16 studies gave 26 comparisons, 11 of the studies in adult glioblastoma.
- **Adult glioblastoma.** Median PFS was longer:
  - under confirmation-based criteria: ratio 1.55 (range 1.33–2.05; 3 studies);
  - under investigator than central reading: 1.27 (1.08–1.40; 3 studies).

### PFS-MCA
- **Tests.**
  - The schedule term predicted the LUMIERE thinning changes within their 95% intervals for 4 of 4 schedules.
  - The Layer 3 ranges covered 5 of 9 held-out ratios.
- **Classification of the 60 arm–benchmark comparisons.**
  - With unreported procedures integrated: none comparable, 59 partially comparable and 1 not directly comparable.
  - In the best case: 13 comparable, 40 partially comparable and 7 not directly comparable.
- **Reporting.** On average, 4.5 of the 6 dimensions were unreported in the trial or the benchmark.
- **Benchmark decisions.** The raw decision (PFS6 above or below the benchmark) could be reversed by measurement differences in 20 of 30 comparisons against NABTC and 15 of 30 against NCCTG.

Full results are in the JSON and CSV files of each folder and in `outputs/`.

## Conclusions supported by these results
- Reported PFS levels in glioma depend materially on MRI timing, progression criteria and reader.
- Comparisons of single-arm PFS6 with historical benchmarks carry measurement uncertainty that can be as large as the margins such trials are designed to detect.
- Direct comparison is best supported when assessment procedures are similar and reported.

These results do not support:
- a correction factor for PFS6;
- a claim that the benchmarks are biased in a particular direction;
- any statement about biological progression.

Clustering shows that recorded dates are tied to assessments, not that progression was delayed. PFS-MCA is exploratory and has not been validated.

## Limitations
- Digitisation was done by a single reader, and only open-access reports were included.
- LUMIERE is a single-centre, newly diagnosed cohort. Its values describe the schedule mechanism and are not recurrent-glioblastoma benchmarks.
- Each within-study category rests on one to three studies.
- No individual patient data from the historical benchmark trials were available.
- The clustering test can give some false positives under heavy censoring.
- Measurement is only one source of non-comparability. Patient selection, prior therapy, molecular profile and era also differ between trials and benchmarks.

## Repository structure
```
real_curves/   search, figure download, digitisation, clustering test, calibration and sensitivity
lumiere/       LUMIERE download, schedule thinning, bootstrap intervals and sensitivity
paired/        within-study search and screening, comparison data, summaries, PFS-MCA
outputs/       make_outputs.py, figures/ (PNG, 300 dpi) and tables/ (CSV)
```

Main data files:
- `real_curves/candidates.csv`: identified trial reports (PMID, PMCID, first author, year, journal, title).
- `real_curves/arms.csv`: one row per digitised arm. It holds the source figure, axis calibration, trace settings, sample size, tumour group, stated MRI interval and reported PFS6.
- `real_curves/curves2.csv`: digitised survival curves on a 3.5-day grid (days 3.5–364).
- `paired/hits_screened_pre2023.csv`, `paired/hits_screened_2023on.csv`: Europe PMC records screened for within-study comparisons.
- `paired/pairs.csv`: within-study comparisons with source and evidence class.
- `paired/mca_trials.csv`: coded assessment procedures of each trial arm and benchmark.

## Reproducing the results
Python 3.11 with the packages in `requirements.txt`. Run each script from inside its own folder. Random seeds are fixed, so reruns give the same numbers.
```
cd real_curves
python layer1.py          # counts, digitisation accuracy, clustering test, landmarks -> layer1_results.json
python layer1_calib.py    # calibration under each arm's own null -> layer1_calib.json
python layer1_sens.py     # smoothing/window sensitivity; synthetic false-positive and detection rates -> layer1_sens.json

cd ../lumiere
python fetch_lumiere.py   # downloads the LUMIERE tables into data/
python thin.py            # thinning experiment -> thin_results.csv, thin_facts.json
python lum_ci.py          # all-study estimates with bootstrap intervals -> lum_ci.json
python lum_sens.py        # grid tolerance and phase, loss rate and death-rule sensitivity -> lum_sens.json

cd ../paired
python pairs_final.py     # study-level summaries and sensitivity -> pairs_final.json
python mca.py             # PFS-MCA tests, application, reversals, worked example -> mca_results.json, mca_application.csv

cd ../outputs
python make_outputs.py    # result figures and tables -> figures/, tables/
```

The search and digitisation steps can be rerun:
- Layer 1: `real_curves/search_trials.py`, `fetch2.py`, `prep.py`, `digitize.py` and `digit2.py`.
- Layer 3: `paired/fetch_pairs.py`, `ctgov_pairs.py` and `code_features.py`.

Online databases change over time, so rerunning the searches may return slightly different records. The extracted files included here are the ones analysed.

## Data sources
All data are public and de-identified. Source figures and full texts are not redistributed; the download scripts retrieve them.
- **Trial reports and figures:** PubMed Central open-access subset (https://www.ncbi.nlm.nih.gov/pmc/).
- **LUMIERE:** Suter Y et al. The LUMIERE dataset: longitudinal glioblastoma MRI with expert RANO evaluation. Sci Data 2022;9:768. CC0 licence, https://doi.org/10.6084/m9.figshare.c.5904905
- **ClinicalTrials.gov:** posted results, retrieved through the public API (version 2).
- **Europe PMC:** open-access full texts, retrieved through the public REST API.
- **Historical benchmarks:**
  - Lamborn KR et al. Neuro Oncol 2008;10:162–170 (NABTC, 15%).
  - Ballman KV et al. Neuro Oncol 2007;9:29–38 (NCCTG, 9%).

Each digitised arm and within-study value is linked to its source report in `real_curves/candidates.csv`, `real_curves/arms.csv` and `paired/pairs.csv`.

## Licence
Code: MIT (see `LICENSE`). Extracted data tables: CC BY 4.0.
