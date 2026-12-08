# Evaluation protocols for classification and regression

Code, notebooks and report for the CENG 463 Machine Learning take-home midterm examination.
The study compares classical and ensemble models on two public datasets under one fixed evaluation protocol:

- **SUPPORT2** (in-hospital death, binary classification) for Questions 1, 2, 4 and 5;
- **Ames Housing** (sale price in US dollars, regression) for Question 3.

## Purpose

The repository reproduces every table, figure and number in the report.
Data partitions are created once with seed 42 and persisted; every notebook reads them from `data/splits`.
Hyperparameters are tuned by cross-validation on the training set, models are compared on the validation set, and the test set is read once, through a guarded loader, after the candidate models and the selection rule have been frozen.

## Repository layout

```
src/ceng463/      library code: configuration, data loading, splits, preprocessing, model search spaces,
                  evaluation helpers, Ames cleaning and diagnostics, tree and ensemble tools (decision paths,
                  importances, staged curves, timing), leakage demonstration, sampling study, corruption and
                  robustness summaries, paired bootstrap, multi-criteria selection, reporting helpers
notebooks/        one notebook per examination question (01-05), plus the final test evaluation (06)
scripts/          run_all.py executes the notebooks in order; freeze.py freezes the finalized models before the
                  test evaluation; environment_snapshot.py records the hardware
tests/            pytest suite: splits, test-set guard, fit isolation, search spaces, tree tools, bootstrap,
                  corruption, selection utilities, freeze record, API contract
data/raw/         downloaded datasets (not committed) and SHA256SUMS
data/splits/      persisted row indices of the training, validation and test sets
data/annotations/ hand-written notes on the selected validation errors (read by notebook 02)
artifacts/        generated tables (.tex), figures (.pdf), metrics and the result macros; freeze.json and
                  frozen/ (the frozen models, committed) record what the test evaluation reads
report/           LaTeX source of the report, bibliography and the protocol diagram
```

## Environment

Python 3.12 and the library versions listed in `requirements.txt` (scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2).

With [uv](https://docs.astral.sh/uv/):

```
uv sync
uv run python scripts/run_all.py
```

With pip, from the repository root (the first line of `requirements.txt` installs the package itself):

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py
```

The report is built with [Tectonic](https://tectonic-typesetting.github.io/) or any LaTeX distribution that provides `natbib`, `cleveref`, `siunitx` and TikZ:

```
cd report
tectonic -X compile main.tex
```

## Data acquisition and checksums

The raw files are downloaded on first use by `ceng463.data` into `data/raw/` and verified against the SHA-256 sums in `data/raw/SHA256SUMS`; a changed upstream file raises an error instead of being analysed.

| File | Source |
|---|---|
| `support2.csv` | UCI Machine Learning Repository, dataset 880 |
| `AmesHousing.txt` | De Cock (2011), Journal of Statistics Education 19(3) |

The loaders also assert the documented shapes and target counts (9,105 × 48 and 2,360 deaths for SUPPORT2; 2,930 × 82 for Ames).

The files are not shipped because the providers state no redistribution terms. If a download is impossible, place the two files in `data/raw/` under the names above; they are used when their digests match `data/raw/SHA256SUMS`.

## LLM usage material

Section 8 of the report discloses the use of generative AI: the tools, the assistance by kind with the prompts in paraphrase, and its relation to the rules of the examination.

## Run order and expected runtime

`python scripts/run_all.py` executes notebooks 01 to 05 in order from a fresh kernel and writes their outputs into the notebooks. Numerical libraries are limited to one thread so that timing measurements are comparable. On the hardware below notebook 01 takes about half a minute, notebook 02 about three and a half minutes, notebook 03 about one minute, notebook 04 about eighteen minutes (the searches of the forest, gradient boosting, the tree and AdaBoost take about five, two and a half, two and one and a half minutes of it) and notebook 05 about half a minute. Run nothing else on the machine while notebook 04 executes: it measures fitting and prediction times, which notebook 05 uses as the cost criterion of the selection. A rerun of all notebooks from a fresh clone took about twenty minutes and reproduced every table and metric except the timing columns and the cost scores derived from them (a few thousandths in the weighted scores; the selected model was unchanged); the test evaluation is reproduced exactly, because it reads only the frozen files.
Fitted searches and tuned pipelines are written to `artifacts/models/` (not committed; rerunning the notebooks regenerates them).
`python scripts/run_all.py --final-test` runs only notebook 06, the single evaluation of the frozen candidates on the test set, which takes about fifteen seconds; it requires `artifacts/freeze.json`, verifies the SHA-256 digests in it and reads the models from `artifacts/frozen`. The development notebooks are not rerun with it, because that would re-time the models and rewrite the selection record whose hash the freeze recorded.

The kernel prints the warning "Kernel is running over TCP without encryption". It is emitted by Jupyter for local kernels and is harmless.

## Where each table and figure is produced

| Notebook | Artifacts in `artifacts/tables` and `artifacts/figures` |
|---|---|
| `01_q1_data_and_protocol.ipynb` | `q1_dataset_summary`, `q1_audit`, `q1_plausibility`, `q1_split_sizes`, `q1_stratification`, `q1_sampling_sd`, `q1_preprocessing`, `q1_leakage`, `q1_leakage_grid` (tables); `q1_missingness`, `q1_stratification`, `q1_leakage` (figures) |
| `02_q2_classification.ipynb` | `q2_grids`, `q2_tuning`, `q2_metrics`, `q2_per_class`, `q2_ranking`, `q2_imbalance`, `q2_errors`, `q2_error_strata`, `q2_ablation` (tables); `q2_confusion`, `q2_roc_pr`, `q2_threshold` (figures); cross-validation results and out-of-fold probabilities in `artifacts/metrics` |
| `03_q3_regression.ipynb` | `q3_audit`, `q3_missing`, `q3_correlated`, `q3_vif`, `q3_grids`, `q3_metrics`, `q3_logfolds`, `q3_coefficients`, `q3_stability`, `q3_residuals`, `q3_outlier` (tables); `q3_target`, `q3_complexity`, `q3_paths`, `q3_diagnostics` (figures) |
| `04_q4_trees_and_ensembles.ipynb` | `q4_grids`, `q4_selected`, `q4_tree_tuning`, `q4_paths`, `q4_correlation`, `q4_boosting_peaks`, `q4_comparison`, `q4_timing`, `q4_noise_control`, `q4_grouped_importance` (tables); `q4_tree_controls`, `q4_pruning`, `q4_tree`, `q4_forest`, `q4_boosting`, `q4_importance` (figures); cross-validation results and timings in `artifacts/metrics` |
| `05_q5_robustness_and_selection.ipynb` | `q5_cv_stability`, `q5_robustness`, `q5_mcar`, `q5_bootstrap`, `q5_criteria`, `q5_rubrics`, `q5_measures`, `q5_mcda`, `q5_swing`, `q5_crossover`, `q5_dirichlet`, `q5_normalisation` (tables); `q5_cv`, `q5_robustness`, `q5_bootstrap`, `q5_sensitivity` (figures); the finalized candidates `artifacts/models/candidate_*.joblib` and `artifacts/metrics/selection.json` |
| `06_q5e_final_test.ipynb` | `q5_test`, `q5_test_per_class`, `q5_test_others`, `q5_test_paired`, `q3_test`, `q3_test_worst` (tables); `q5_test_confusion`, `q5_test_comparison` (figures) |
| `scripts/environment_snapshot.py` | `environment` (table) |

All numbers quoted in the report text are LaTeX macros generated into `artifacts/tables/results_macros.tex`, so the text cannot disagree with the tables.

## Hardware used

AMD Ryzen 7 8845HS, 16 logical cores, 30.6 GiB memory, Linux, Python 3.12.13. The full record is written by `scripts/environment_snapshot.py` to `artifacts/metrics/environment.json`.

## Licence and data citations

The datasets are distributed by their providers and are not redistributed in this repository; consult the provider pages for their terms of use.

- The SUPPORT Principal Investigators (1995), *JAMA* 274(20):1591–1598; Knaus et al. (1995), *Annals of Internal Medicine* 122(3):191–203; Harrell, SUPPORT2 data set, UCI Machine Learning Repository.
- De Cock, D. (2011), Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project, *Journal of Statistics Education* 19(3).
