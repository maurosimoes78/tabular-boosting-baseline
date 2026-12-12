# tabular-boosting-baseline

[![CI](https://github.com/maurosimoes78/tabular-boosting-baseline/actions/workflows/ci.yml/badge.svg)](https://github.com/maurosimoes78/tabular-boosting-baseline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A fast, honest baseline for imbalanced tabular classification. It compares a
logistic regression against **LightGBM** and **XGBoost** under one leakage-safe
protocol, tunes the boosters with **Optuna**, and explains them with **gain**
and **SHAP** importance. Everything runs on a CPU in a few minutes.

I built it as the first thing I run on a new tabular problem: before any feature
engineering, it tells me how far a well-configured booster gets, how much tuning
is actually worth, and which features carry the signal.

## Results

Dataset: [OpenML 40701 "churn"](https://www.openml.org/d/40701) (telecom
customer churn), 5,000 customers, 19 features (4 categorical), **14.1% positives**.
An 80/20 stratified split gives 4,000 training rows and 1,000 test rows. The test
set is never used for training, model selection or tuning.

All numbers below come from `tabboost run --trials 40 --n-jobs 4` (seed 42). CV
figures are the mean ± std over 5 stratified folds of the training split. PR-AUC
is average precision; for this dataset a random ranker scores 0.14.

| Model | Params | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---|---|---|---|---|
| Logistic regression | default | 0.8226 ± 0.0205 | 0.4544 ± 0.0416 | 0.8158 | 0.4428 | 0.1670 |
| LightGBM | default | 0.9186 ± 0.0223 | 0.8762 ± 0.0297 | **0.9241** | 0.8757 | 0.0395 |
| XGBoost | default | **0.9246 ± 0.0163** | 0.8791 ± 0.0228 | 0.9121 | 0.8643 | 0.0431 |
| LightGBM | Optuna, 40 trials | 0.9223 ± 0.0253 | 0.8826 ± 0.0294 | 0.9201 | 0.8777 | **0.0375** |
| XGBoost | Optuna, 40 trials | 0.9233 ± 0.0231 | **0.8831 ± 0.0273** | 0.9221 | **0.8780** | 0.0385 |

![CV comparison](assets/cv_comparison.png)
![ROC and precision-recall curves on the test set](assets/test_curves.png)

What I take from these numbers:

- **Gradient boosting roughly doubles PR-AUC** over the linear baseline (0.44 → 0.88
  on the test set). The churn signal lives in thresholds and interactions, such as
  heavy daytime usage combined with several service calls, which a linear model
  on standardized inputs cannot express.
- **Tuning is worth little here.** Forty Optuna trials moved test PR-AUC by +0.002
  (LightGBM) and +0.014 (XGBoost). Both changes are well inside one CV standard
  deviation (~0.03). The defaults are already close to the ceiling of this
  feature set. The main gain from tuning was calibration: the Brier score
  improved for both boosters.
- **LightGBM and XGBoost are statistically tied.** Their ranking flips between CV
  and test, which is exactly what overlapping error bars predict.

### Class reweighting: an ablation

The default policy weights the positive class by `negatives / positives`, computed
on each training fold. The same comparison with no reweighting
(`tabboost compare --imbalance none`):

| Model | Test PR-AUC (balanced) | Test PR-AUC (none) | Test Brier (balanced) | Test Brier (none) |
|---|---|---|---|---|
| Logistic regression | 0.4428 | 0.4583 | 0.1670 | 0.0980 |
| LightGBM | 0.8757 | 0.8762 | 0.0395 | 0.0369 |
| XGBoost | 0.8643 | 0.8807 | 0.0431 | 0.0343 |

Reweighting does **not** improve threshold-free ranking metrics on this dataset,
and it makes the probabilities less calibrated (worse Brier). That is expected:
reweighting changes where a 0.5 threshold falls, not how rows are ordered. I keep
it as the default because the usual next step is picking an operating threshold
for recall. The ablation is one flag away, so the trade-off stays visible rather
than assumed.

### Optuna studies

The objective is the 5-fold CV PR-AUC on the training split. TPE sampling is
seeded, and a median pruner stops trials whose running fold mean falls behind.

| Study | Best CV PR-AUC (selection folds) | Trials | Pruned |
|---|---|---|---|
| LightGBM | 0.8849 | 40 | 1 |
| XGBoost | 0.8821 | 40 | 1 |

The "CV" columns in the results table are **not** these selection scores. Every
reported CV is recomputed on a different fold assignment (seed + 1). Otherwise
a tuned model's CV would simply be its winning trial, which is biased upward.

| | LightGBM | XGBoost |
|---|---|---|
| Optimisation history | ![](assets/lightgbm_optuna_history.png) | ![](assets/xgboost_optuna_history.png) |
| Hyperparameter importance (fANOVA) | ![](assets/lightgbm_optuna_param_importance.png) | ![](assets/xgboost_optuna_param_importance.png) |

### Feature importance: gain vs SHAP

Gain says how much each feature reduced the training loss. Mean |SHAP| on the
test set says how much each feature moved the predictions on unseen customers.
Both boosters agree on the top three features:

| Rank | LightGBM gain | LightGBM mean \|SHAP\| | XGBoost gain | XGBoost mean \|SHAP\| |
|---|---|---|---|---|
| 1 | total_day_minutes | total_day_minutes | total_day_minutes | total_day_minutes |
| 2 | number_customer_service_calls | number_customer_service_calls | number_customer_service_calls | number_customer_service_calls |
| 3 | total_eve_minutes | international_plan_0 | international_plan_0 | international_plan_0 |
| 4 | international_plan_0 | total_eve_minutes | total_eve_minutes | total_eve_minutes |
| 5 | total_intl_minutes | total_intl_calls | total_intl_minutes | total_intl_minutes |

![XGBoost SHAP summary](assets/xgboost_shap_summary.png)

The SHAP summary makes the mechanisms readable:

- Churn risk rises sharply with the number of customer-service calls.
- Risk rises with high daytime minutes.
- Customers *with* an international plan are at higher risk; in the figure,
  `international_plan_0 = 0` pushes predictions up.
- Few international calls also push predictions up.

| | LightGBM | XGBoost |
|---|---|---|
| Gain | ![](assets/lightgbm_gain_importance.png) | ![](assets/xgboost_gain_importance.png) |
| Mean \|SHAP\| | ![](assets/lightgbm_shap_importance.png) | ![](assets/xgboost_shap_importance.png) |

## Evaluation protocol

1. **One stratified hold-out split** (20%). Nothing trains, tunes or selects on it.
2. **Stratified 5-fold CV on the training split.** It produces the comparison
   numbers and serves as the Optuna objective, on separate fold assignments.
3. **Everything that learns from data sits inside a scikit-learn `Pipeline`:**
   median/mode imputation, standardization (for the linear model only), the
   one-hot vocabulary, and the positive-class weight. So it is refitted on the
   training rows of every fold.
4. **The final model is refitted on the whole training split** and scored once
   on the test set.

The test suite enforces these points (see [Tests](#tests)).

## Design

The code is small, but each moving part sits behind an interface, so adding a
model family or a split scheme means adding a class rather than editing the
others.

| Pattern | Where | Role |
|---|---|---|
| **Strategy** | `models.ModelStrategy` | Estimator, search space, importance and SHAP explainer per model family |
| **Strategy** | `pipeline.ImbalancePolicy` | `balanced` vs `none` positive-class weight |
| **Strategy + Adapter** | `data.DatasetSource`, `data.OpenMLSource` | OpenML ARFF → typed `Dataset`; `SyntheticSource` for offline tests |
| **Factory** | `models.ModelFactory`, `experiment.make_source` | Build strategies and sources from CLI names |
| **Pipeline** | `pipeline.build_pipeline` | `ColumnTransformer` → model, fitted as one unit |
| **Template Method** | `evaluation.Evaluator.evaluate` | Fixed split → fit → score → aggregate; subclasses only define `splits()` (`StratifiedCVEvaluator`, `HoldoutEvaluator`) |
| **Observer** | `evaluation.FoldObserver`, `tuning.PruningObserver` | Per-fold callbacks; Optuna pruning plugs in without touching the evaluator |
| **Facade / composition root** | `experiment.Experiment` | Wires source, factory, policy, evaluators, tuner and plots; the CLI only parses arguments |

```
src/tabboost/
  data.py           dataset sources (OpenML churn, synthetic)
  preprocessing.py  ColumnTransformer: impute / scale / one-hot
  pipeline.py       imbalance policies + Pipeline assembly
  models.py         model strategies + factory
  metrics.py        ROC-AUC, PR-AUC, Brier
  evaluation.py     template-method evaluators + fold observers
  tuning.py         Optuna tuner with pruning
  explain.py        gain and SHAP importance
  plots.py          report figures
  experiment.py     facade: compare / tune / explain / report
  cli.py            `tabboost` command
```

## Usage

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

tabboost compare                          # default params, CV + test, all three models
tabboost tune --models lightgbm --trials 60
tabboost run --trials 40 --n-jobs 4       # compare + tune boosters + SHAP + report
tabboost run --dataset synthetic --trials 5 --folds 3   # offline smoke run
```

Useful flags: `--imbalance {balanced,none}`, `--metric {pr_auc,roc_auc,brier}`
(the tuning objective), `--folds`, `--test-size`, `--seed`, `--out`, and
`--cache-dir` (where the OpenML download is cached).

Each run writes into `--out` (default `results/`):

- `metrics.json`: dataset facts, config, per-model CV/test metrics,
  hyperparameters, and the top features by gain and SHAP.
- `summary.md`: the results table.
- The figures shown above.

The full `run` with 40 trials per booster took 4–6 minutes on 4 CPU threads across my runs.

## Tests

```bash
pytest                 # 42 offline tests on a synthetic imbalanced dataset, ~10 s
pytest -m network      # downloads the real OpenML dataset and checks its shape
```

- **Leakage** (`tests/test_leakage.py`):
  - Folds are disjoint, stratified and cover every row.
  - Imputer medians and scaler means equal the *training-fold* statistics, not
    the full-data ones.
  - The class weight is recomputed per fold.
  - Categories that appear only in the test rows are never encoded.
  - Shuffled labels score like chance (ROC-AUC ≈ 0.5).
  - Driving the real `Experiment` shows that Optuna never evaluates a test row.
    I checked that this test fails when the tuner is handed the full dataset.
- **Metrics:**
  - Perfect and inverted rankings score as expected.
  - Results match scikit-learn.
  - A random ranker gets PR-AUC ≈ prevalence.
  - Invalid inputs are rejected.
- **Pipeline and models:**
  - Only the linear model is scaled.
  - Unseen categories and NaNs are handled.
  - Weights reach every estimator.
  - Importances are normalized.
  - Search spaces round-trip through `FixedTrial`.
- **Explainability:** SHAP values are additive, i.e. they reconstruct the raw
  margin, for XGBoost, LightGBM and the linear model.
- **CLI:** end-to-end runs write the report and every figure.

CI runs ruff plus the offline suite on Ubuntu (Python 3.10–3.12) and Windows
(3.11). A separate job downloads the real dataset and runs a quick end-to-end
experiment.

## License

[MIT](LICENSE) © 2026 Mauro Simoes
