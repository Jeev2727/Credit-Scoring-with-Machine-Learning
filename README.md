# Credit Scoring with Machine Learning: Accurate, Calibrated, and Explainable Default Prediction
EECE-5644 Machine Learning and Pattern Recognition, Fall 2026, **Group 15**
Gagana Chakrabhavi Venkatappa, Jeevan Mandala

Binary classification of serious delinquency (90+ days past due within 2 years) on the Kaggle
*Give Me Some Credit* data. We compare a raw-feature logistic regression baseline, a weight-of-evidence (WoE)
scorecard, a random forest and gradient boosting on ranking, calibration and expected decision cost.

## Quick start
```bash
pip install -r requirements.txt        # or, for the exact versions used in the report: uv sync  (uv.lock)
# 1. put Kaggle's cs-training.csv in data/   (see data/README.md)
# 2. run everything: data -> tune -> verify -> calibrate -> evaluate -> explain -> ablate -> report
python run_pipeline.py
```
The final step writes `TPG15-EECE5644_2026Fall_Term_Project_Report.pdf` in the project root (needs a LaTeX
installation with `latexmk`; otherwise run `python run_pipeline.py --stages report --no-pdf` and upload the
`report/` folder to Overleaf, compiler pdfLaTeX, main file `main.tex`).

Expected run time on a 4–8 core laptop with the full budget: roughly 1–2 hours, almost all of it in tuning
the random forest and gradient boosting (`--budget medium` roughly halves it; the report's tables state the
budget that was used). Stages are cached in `results/`, so you can rerun any of them:
```bash
python run_pipeline.py --stages tune --models hgb      # re-tune one model
python run_pipeline.py --stages evaluate explain report
```

## Notebooks (`notebooks/`)
Each notebook runs on its own: it reuses cached results and only computes what is missing.
Set `SOURCE = "real"` (default) in the first cell.

| notebook | content | report section |
|---|---|---|
| 01_data_exploration | audit, missing values, 96/98 codes, extreme ratios, duplicates, monotone-binning check, EDA figures (labels: training split only) | II |
| 02_preprocessing_and_cleaning | transformers, splits, pipelines, cleaning ablation | II-C, II-D, IV-A |
| 03_logistic_regression_from_scratch | gradient check, plain vs Nesterov GD, sklearn agreement, class-weight shift | III-B, IV-B |
| 04_woe_scorecard | WoE binning, IV, points table, scoring an applicant, reason codes, Reg B | III-C, IV-C |
| 05_tree_models_tuning | search spaces, CV results, early stopping | III-D/E/G, IV-D |
| 06_calibration_thresholds_costs | calibration, Bayes vs empirical thresholds, bootstrap, DeLong, costs, duplicate sensitivity | III-A, III-H–J, IV-E–H |
| 07_explainability_and_fairness | permutation importance, partial dependence, age analysis, build report | III-K/L, IV-I, IV-K |

## Code (`src/`)
| module | what it does |
|---|---|
| `config.py` | paths, seed, split fractions, cost ratios, compute budgets |
| `data.py` | load, audit, clean (age < 18 only), stratified 60/10/10/20 split, training-split risk-profile check, duplicate overlap |
| `preprocessing.py` | sentinel handler, median imputer (+flags), standardiser |
| `logreg_gd.py` | L2 logistic regression with Nesterov-accelerated gradient descent (from scratch) |
| `woe.py` | supervised monotone WoE binning and IV (from scratch) |
| `models.py` | the four pipelines, search spaces, CV tuning, scorecard points and reason codes |
| `calibration.py` | none / Platt / isotonic, chosen by CV log-loss on V1 |
| `evaluation.py` | metrics, cost model, Bayes & empirical thresholds, bootstrap, fast DeLong |
| `explain.py` | permutation importance, log-odds partial dependence, age-band analysis |
| `plots.py` | all report figures |
| `pipeline.py` | the cached stages used by `run_pipeline.py` and the notebooks |
| `report_export.py` | writes every number/table/result-dependent sentence to `report/generated/` |
| `synth.py` | synthetic stand-in for smoke tests only |

## Changes after the proposal review
* Tuning, calibration and threshold selection use separate data: 5-fold CV inside the 60 % training split,
  V1 (10 %) for calibration, V2 (10 %) for thresholds, and the test split (20 %) only once at the end.
* Added a raw-feature logistic regression baseline (median imputation and standardisation only).
* Boosting: scikit-learn `HistGradientBoostingClassifier`, randomized search (30 candidates), early stopping
  (patience 30, 10 % internal hold-out), refit on log-loss.
* Explainability for the tree models: permutation importance and partial dependence, compared with the
  scorecard's points.
* Class imbalance: Bayes threshold 1/(1+k) on calibrated PDs (decline iff PD >= t); class weights tested as an
  ablation for all four models.
* Bootstrap confidence intervals and DeLong tests; age analysis (ablation, age bands, Regulation B age-point check).

## Changes after the final-report review
* Every exploratory analysis that uses the labels (default rates, risk profiles, class-conditional plots) runs on
  the training split only; whole-file counts are documentation. A training-split rule (`data.risk_profile_check`)
  reproduces the three features exempted from monotone WoE binning.
* Exact duplicates: overlap across splits is counted (`data.duplicate_overlap`) and its effect measured by
  scoring the test split without copied rows and by refitting on de-duplicated training data
  (`pipeline.duplicate_sensitivity`, Appendix table).
* Random forest added to the class-weighting ablation; software versions and the seed are recorded in
  `results/meta.json` and printed in the report's appendix.
