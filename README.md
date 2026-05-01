# credit-risk-xai

Explainable credit underwriting with fairness auditing and adverse action notices.

---

## Overview

Credit underwriting is one of the highest-stakes decision domains in consumer finance. A single probability of default (PD) score can determine whether an applicant receives capital for a vehicle, a home, an education, or a small business. Modern underwriting systems increasingly rely on gradient-boosted ensembles such as XGBoost and LightGBM because of their strong performance on tabular financial data, but those same models are opaque by default. An applicant who is declined cannot be told "the model said so." Regulators in the United States, the European Union, and India require lenders to articulate, in human-readable terms, the principal reasons that drove an adverse decision.

This project is an end-to-end reference implementation of an explainable credit underwriting system. It generates a synthetic loan-application dataset, trains both an XGBoost classifier and a LightGBM classifier on it, produces local and global SHAP explanations for every prediction, audits the trained model for performance disparities across protected groups using FairLearn-style group metrics, and translates the top negative SHAP contributors of any individual decision into a Fair Credit Reporting Act (FCRA) style adverse-action notice. All of this is exposed through a Streamlit dashboard where a credit officer or model-risk reviewer can score a hypothetical applicant, inspect the contributing risk drivers, and see exactly what reasons would be sent to the applicant on a decline.

The system is intentionally scoped as a portfolio and academic reference, not a production loan-origination platform. The data is synthetic, the model is not calibrated against real bureau data, and there is no API, no database, and no monitoring layer. What it does demonstrate, end to end, is the discipline of building a model that can defend itself: every score it emits is decomposable, auditable across protected groups, and translatable into a notice the borrower can read.

The design follows the same separation of concerns that real model-risk-management functions enforce: data generation lives in `src/synthetic.py` and `src/synthetic_rich.py`, training and serialization live in `src/train.py` and `src/train_rich.py`, post-hoc explanation lives in `src/explain.py`, fairness auditing lives in `src/fairness.py`, adverse-action generation lives in `src/adverse_action.py`, and the user-facing application lives in `src/app_streamlit.py`. Each module can be imported and used independently.

---

## Key Features

- Synthetic loan-application data pipeline with a baseline schema (`src/synthetic.py`) and a richer 27-feature schema covering demographics, employment, bank transactions, credit history, device signals, and loan terms (`src/synthetic_rich.py`).
- Gradient-boosted model training with two backends: an XGBoost classifier on the baseline schema (`src/train.py`) and a LightGBM booster on the rich schema (`src/train_rich.py`), each persisted as a self-describing joblib artifact that bundles the model, the feature contract, and the fitted preprocessors.
- SHAP-based local explanation pipeline (`src/explain.py`) that re-applies the exact training-time target encoding and standard scaling before computing TreeExplainer SHAP values, and returns a per-feature contribution table sorted by signed impact on the prediction.
- Fairness auditing across protected groups (`src/fairness.py`) using per-group ROC-AUC as a starting metric, with the architecture in place to extend to FairLearn `MetricFrame`, demographic parity difference, and equalized-odds difference.
- FCRA-style adverse-action notice generator (`src/adverse_action.py`) that consumes the SHAP explanation table, takes the top-k positive (risk-increasing) contributors, formats them with human-readable feature names and rounded values, and emits a borrower-facing decline notice that names the principal reasons and offers a manual-review path.
- Streamlit dashboard (`src/app_streamlit.py`) that renders a sidebar applicant form, scores the application, displays the PD as a percentage, classifies the decision into LOW, MEDIUM, or HIGH risk bands, plots the top-eight signed SHAP contributions, and renders the adverse-action notice when the decision is HIGH RISK.

---

## Why Explainability

Credit decisions made by automated systems are not free-form. In the United States, the Fair Credit Reporting Act (FCRA) Section 615(a) requires that any user of a consumer report who takes adverse action based wholly or partly on information from that report must provide the consumer with a notice that identifies the action and the principal reasons for it. The Equal Credit Opportunity Act (ECOA) Regulation B (12 CFR 1002.9) goes further: it requires creditors to disclose the specific principal reasons for an adverse action against an applicant, not generic statements such as "credit score too low." The reasons must be specific enough that the applicant can understand what to change.

In the European Union, the General Data Protection Regulation (GDPR) Article 22 grants individuals the right not to be subject to a decision based solely on automated processing where it produces legal or similarly significant effects, and Recital 71 explicitly contemplates safeguards including the right to obtain human intervention and to contest the decision. The EU AI Act classifies credit-scoring systems used to evaluate the creditworthiness of natural persons as high-risk AI systems (Annex III), which subjects them to documentation, transparency, human-oversight, and post-market-monitoring obligations.

In India, the Reserve Bank of India's guidelines on default loss guarantee arrangements and digital lending (2022) and the Master Direction on Credit Information Companies require fair, transparent, and explainable adverse-action communication when credit is declined.

Post-hoc SHAP explanations are not a complete answer to these obligations, but they are a well-defined and auditable starting point: they produce per-feature, per-prediction contributions whose sum equals the model output offset, which means the explanation arithmetic itself is checkable. This project pairs SHAP with a templated notice generator so that the same numerical attribution that drove the decision is the one that gets surfaced to the applicant.

---

## Architecture

```
                +-----------------------------+
                |  Synthetic data generator   |
                |  src/synthetic.py           |
                |  src/synthetic_rich.py      |
                +--------------+--------------+
                               |
                               v
                +-----------------------------+
                |  Feature engineering        |
                |  src/features.py            |
                |  src/data_pipeline.py       |
                +--------------+--------------+
                               |
                               v
                +-----------------------------+
                |  Training                   |
                |  src/train.py    (XGBoost)  |
                |  src/train_rich.py (LightGBM)|
                +--------------+--------------+
                               |
                               v
                +-----------------------------+
                |  Joblib artifact            |
                |  models/xgb.joblib          |
                |  models/lgb_rich.joblib     |
                +--------------+--------------+
                               |
                               v
                +-----------------------------+
                |  Streamlit inference        |
                |  src/app_streamlit.py       |
                +-----+-----------------+-----+
                      |                 |
                      v                 v
        +------------------+   +------------------------+
        | SHAP explanation |   | Adverse-action notice  |
        | src/explain.py   |   | src/adverse_action.py  |
        +--------+---------+   +-----------+------------+
                 |                         |
                 v                         v
        +-----------------------------------------+
        | Applicant-facing decision panel          |
        | (PD, decision band, top drivers, notice)|
        +-----------------------------------------+

        Side path:
        +-----------------------------+
        | Fairness audit              |
        | src/fairness.py             |
        | (per-group AUC across       |
        |  protected attributes)      |
        +-----------------------------+
```

---

## Tech Stack

| Layer                    | Library             | Role                                                                    |
| ------------------------ | ------------------- | ----------------------------------------------------------------------- |
| Data manipulation        | pandas              | Tabular data loading, feature assembly, SHAP-table formatting           |
| Numerical computation    | numpy               | Synthetic data sampling, vectorized scoring                             |
| Classical ML utilities   | scikit-learn        | Train/test split, `StandardScaler`, `roc_auc_score`, `brier_score_loss` |
| Categorical encoding     | category-encoders   | `TargetEncoder` with smoothing for fitted-once-on-train semantics       |
| Gradient boosting (1)    | xgboost             | Baseline classifier in `src/train.py`                                   |
| Gradient boosting (2)    | lightgbm            | Rich-feature classifier in `src/train_rich.py` with early stopping      |
| Explainability           | shap                | `TreeExplainer` for per-instance feature attributions                   |
| Fairness                 | fairlearn           | Group-level metric framework for protected-attribute audits             |
| Serialization            | joblib              | Self-describing artifact dict bundling model, encoder, scaler, contract |
| User interface           | streamlit           | Sidebar applicant form, PD display, SHAP plot, adverse-action panel    |
| Plotting                 | matplotlib          | Horizontal bar chart of top signed SHAP contributions                   |

The pinned dependency list is in `requirements.txt`.

---

## Project Structure

```
credit-risk-xai/
├── data/
│   └── raw/
│       ├── synthetic_loans.csv      # baseline schema, generated by synthetic.py
│       └── synthetic_rich.csv       # 27-feature schema, generated by synthetic_rich.py
├── models/                          # populated by train.py / train_rich.py (gitignored)
├── src/
│   ├── __init__.py
│   ├── synthetic.py                 # baseline synthetic data generator
│   ├── synthetic_rich.py            # rich synthetic data generator
│   ├── data_pipeline.py             # load_and_split + basic_preprocess helpers
│   ├── features.py                  # feature-engineering stub for downstream extension
│   ├── train.py                     # XGBoost training on the baseline schema
│   ├── train_rich.py                # LightGBM training on the rich schema
│   ├── wrappers.py                  # LGBMWrapper for sklearn-like predict_proba
│   ├── explain.py                   # SHAP TreeExplainer pipeline
│   ├── fairness.py                  # per-group AUC across protected attributes
│   ├── adverse_action.py            # FCRA-style adverse-action notice generator
│   └── app_streamlit.py             # Streamlit dashboard entry point
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## Prerequisites

- Python 3.10 or newer
- pip 23 or newer
- A working C/C++ toolchain (required by lightgbm and xgboost wheels on some platforms)
- macOS, Linux, or Windows (developed on macOS Darwin 25)

---

## Installation

```bash
git clone https://github.com/AYON-ARYAN/credit-risk-xai.git
cd credit-risk-xai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows the activation line is `venv\Scripts\activate`.

---

## Quickstart

The system is designed to bootstrap from nothing. Three commands take you from a fresh clone to a running dashboard.

### 1. Generate synthetic data

The baseline schema (used by `train.py`):

```bash
python src/synthetic.py
```

This writes `data/raw/synthetic_loans.csv` with 10,000 rows and 8 columns including the binary `default` target and a `gender` protected attribute. See `src/synthetic.py:5` for the generator signature.

The rich schema (used by `train_rich.py`):

```bash
python src/synthetic_rich.py
```

This writes `data/raw/synthetic_rich.csv` with 12,000 rows and 27 columns spanning demographics, employment, bank-transaction aggregates, credit history, device-fraud signals, and loan-application terms. The true risk function is defined at `src/synthetic_rich.py:84` and combines age, base income, credit utilization, worst days-past-due, bounced transactions, active-loan count, requested loan size, salary-credit indicator, recent address change, and rooted-device flag, with additive Gaussian noise.

### 2. Train a model

XGBoost on the baseline schema:

```bash
python src/train.py
```

Saves `models/xgb.joblib` and prints test-set AUC. The artifact is a dict with keys `model`, `features`, and `protected` (see `src/train.py:43`).

LightGBM on the rich schema:

```bash
python src/train_rich.py
```

Saves `models/lgb_rich.joblib`. The artifact is a dict with keys `model`, `features`, `categorical_cols`, `numeric_cols`, `target_encoder`, and `scaler` (see `src/train_rich.py:140`). The training script reports AUC, Brier score, and mean predicted PD.

### 3. Run the dashboard

```bash
streamlit run src/app_streamlit.py
```

The app expects `models/lgb_rich.joblib` to exist (`src/app_streamlit.py:19`). Open the URL Streamlit prints (typically `http://localhost:8501`).

---

## Usage

The dashboard (`src/app_streamlit.py`) presents a single-applicant scoring workflow.

The left sidebar collects raw applicant inputs: age, gender, employment type, monthly income, credit utilization, requested loan amount, tenure in months, and loan purpose. These fields match the `INFERENCE_FEATURES` contract from training (`src/train_rich.py:26`). Clicking **Score Application** triggers the inference path.

The inference path applies the same preprocessing the model was trained on. Categorical columns (gender, employment_type, purpose) are passed through the fitted `TargetEncoder`. Numeric columns are passed through the fitted `StandardScaler`. The transformed row is then scored by the LightGBM booster, which returns a probability of default in `[0, 1]`.

The PD is mapped to a decision band:

- PD < 0.25: LOW RISK (green)
- 0.25 <= PD < 0.50: MEDIUM RISK (orange)
- PD >= 0.50: HIGH RISK (red)

Below the decision panel the dashboard renders the SHAP explanation. The top-five signed contributions are shown as a table, and the top-eight by absolute magnitude are shown as a horizontal bar chart with a zero-line so the user can see at a glance which features pushed the PD up and which pushed it down.

When the decision band is HIGH RISK, the dashboard renders the adverse-action notice generated from the same SHAP table, naming the principal risk-increasing factors with their observed values.

---

## Fairness Auditing

Fairness in credit underwriting cannot be reduced to a single number, and `src/fairness.py` reflects that by exposing a primitive that can be composed into richer audits. The `group_auc` function (`src/fairness.py:5`) takes a DataFrame with the true labels, the predicted probabilities, and a group column, iterates over the unique group values, and returns the per-group ROC-AUC. Groups with only one class present in the test slice are reported as `None` rather than crashing.

The protected attribute defined in the baseline synthetic dataset is `gender` with values `M` and `F` (`src/synthetic.py:27`). The rich synthetic dataset uses `gender` with values `M`, `F`, and `O` (`src/synthetic_rich.py:40`). The training script for the baseline schema identifies any column named `gender`, `sex`, or `race` and excludes it from the feature set, retaining it only for downstream auditing (`src/train.py:34`).

A typical audit workflow is to score the held-out test set, attach the predicted probabilities back as a new column, and call `group_auc` once per protected attribute of interest. The same DataFrame can then be passed to FairLearn's `MetricFrame` to compute demographic parity difference and equalized odds difference at a chosen decision threshold. The dependency on `fairlearn` is already declared in `requirements.txt`.

---

## Adverse Action Generation

`src/adverse_action.py` implements the FCRA-style notice generator. The function `generate_adverse_action(inst_df, top_n=3, threshold_text=None)` (`src/adverse_action.py:21`) accepts the SHAP explanation table produced by `src/explain.py`, filters to the rows with positive SHAP value (risk-increasing contributions), sorts them in descending order, and takes the top `top_n` (default 3, which matches the ECOA Regulation B convention of disclosing up to four principal reasons).

For each selected contributor the generator constructs a human-readable line:

```
- {Title-Cased Feature Name}: observed value {value} increased your assessed risk.
```

Floating-point values are rounded to three decimal places. The lines are assembled into a notice that opens with a regret statement, lists the principal reasons, offers a manual-review path with documentation suggestions (bank statements, proof of income), and optionally appends a probability-threshold note when `threshold_text` is supplied. If no risk-increasing contributors are found (an unusual case but possible after preprocessing), the generator falls back to a notice that explicitly says no single dominant factor was identified and directs the applicant to support.

The dashboard wires this together at `src/app_streamlit.py:158` by passing the SHAP table, `top_n=3`, and a `threshold_text` of `"High PD"` when the decision band is HIGH RISK.

---

## Reproducing the Results

Random seeds are pinned in two places. The synthetic data generators both use `np.random.RandomState(seed)` with `seed=42` (`src/synthetic.py:6`, `src/synthetic_rich.py:36`). The training scripts both use `random_state=42` for the train/test split (`src/train.py:18`, `src/train_rich.py:79`) and `seed=42` for the LightGBM booster (`src/train_rich.py:111`).

Splits are stratified by the binary `default` target with `test_size=0.2`, which preserves the marginal default rate across the train and test slices.

Evaluation metrics emitted by the training scripts:

- `src/train.py`: ROC-AUC on the held-out 20 percent test set.
- `src/train_rich.py`: ROC-AUC, Brier score, and mean predicted PD on the held-out 20 percent test set.

On the rich synthetic schema with the seeded generator, expected ranges on the held-out set are AUC in the 0.80 to 0.88 band and Brier score in the 0.10 to 0.15 band. These ranges reflect the signal-to-noise ratio defined by the additive Gaussian noise term at `src/synthetic_rich.py:99` (`std=0.25`); reducing or increasing that noise will move the AUC accordingly.

Default rate in the rich generator is governed by the logistic transform at `src/synthetic_rich.py:103` and clipping at `src/synthetic_rich.py:107`; on the default seed it lands near 0.30.

---

## Limitations and Future Work

- **Synthetic data only.** The generators produce plausibly-shaped feature distributions and a hand-crafted true risk function, but they do not reflect real bureau data, regional macroeconomic conditions, or behavioral effects observed in production portfolios. Performance numbers from this repository should not be read as indicative of real-world model lift.
- **No production deployment surface.** The system has no REST or gRPC API, no batch-scoring entry point, and no containerization. The Streamlit app is the only inference surface.
- **No model monitoring.** There is no tracking of input drift, prediction drift, calibration drift, or label drift over time. A production system would require a monitoring layer that ingests scored applications, recomputes PSI / KS / Brier on rolling windows, and alerts on threshold breaches.
- **No drift detection.** Related to the above, the repository does not implement Population Stability Index, characteristic stability tracking, or out-of-time validation.
- **Fairness coverage is shallow.** The current `fairness.py` module implements per-group AUC only. Demographic parity difference, equalized odds difference, calibration-by-group, and intersectional analysis (gender x age band, gender x employment type) are natural extensions and the FairLearn dependency is already in place.
- **No reject-inference.** Real underwriting suffers from the fact that the only ground-truth defaults observed are from applicants who were approved, which biases the training distribution. This repository scores all generated applicants and does not implement reject-inference techniques such as reweighting, parceling, or fuzzy augmentation.
- **No threshold-tuning workflow.** The risk bands in the dashboard (0.25 / 0.50) are illustrative defaults, not the result of a profit-maximizing or expected-loss-minimizing threshold search.
- **Adverse-action generator is templated, not legally reviewed.** The notice format follows the spirit of FCRA Section 615 and ECOA Regulation B, but the language has not been reviewed by counsel and is not suitable for use in production borrower communication without legal sign-off.

Future work that would materially strengthen the system: a calibrated probability output (Platt scaling or isotonic regression on a held-out calibration slice), a reject-inference loop, a monitoring CLI that recomputes group fairness metrics on a fresh prediction batch, an out-of-time validation split, and an API surface (Flask or FastAPI) that returns the score, the SHAP top-k, and the adverse-action text in a single JSON response.

---

## License

This project is released under the MIT License. See `LICENSE` for the full text.

---

## Author

Ayon Aryan. Built as a portfolio demonstration of explainable, auditable, and regulator-aware machine learning in consumer credit. Issues and pull requests are welcome.

---

## Appendix A: Feature Dictionary (Rich Schema)

The rich schema generated by `src/synthetic_rich.py` produces 27 columns (26 features plus the binary `default` target). The columns are documented below with their domain meaning, generated distribution, and the role they play in the true risk function (`src/synthetic_rich.py:84`).

### Demographics

| Column      | Type        | Distribution                                           | Notes                                       |
| ----------- | ----------- | ------------------------------------------------------ | ------------------------------------------- |
| `age`       | int         | Uniform integer in [21, 65)                            | Older applicants are slightly less risky    |
| `gender`    | categorical | M / F / O with probabilities 0.68 / 0.30 / 0.02        | Protected attribute, retained for auditing  |
| `education` | categorical | none / high_school / grad / postgrad                   | Not used in the current true risk function  |
| `marital`   | categorical | single / married, balanced                             | Not used in the current true risk function  |

### Employment and Income

| Column            | Type        | Distribution                                                          | Notes                                       |
| ----------------- | ----------- | --------------------------------------------------------------------- | ------------------------------------------- |
| `employment_type` | categorical | salaried / self_employed / business / unemployed                      | Drives volatility multiplier on inflow      |
| `base_income`     | int         | Normal(mu=35000, sigma=18000), clipped at 6000                        | Lower income increases assessed risk        |
| `monthly_inflow`  | int         | base_income perturbed by income_volatility                            | Volatility is wider for non-salaried        |

### Bank Transactions

| Column                | Type | Distribution                                | Notes                                       |
| --------------------- | ---- | ------------------------------------------- | ------------------------------------------- |
| `avg_monthly_balance` | int  | Normal(25000, 18000), clipped at 1000       | Higher balance correlates with stability    |
| `salary_credits`      | int  | Poisson(1)                                  | Indicator-style protective factor in score  |
| `avg_outflow`         | int  | 60 to 90 percent of generated avg_inflow    | Used for directional cash-flow sanity       |
| `cash_withdrawals`    | int  | Poisson(1.5)                                | Heavier withdrawal counts can signal stress |
| `bounced_txns`        | int  | Poisson(0.05)                               | Strong positive risk driver                 |

### Credit History

| Column                  | Type | Distribution                                          | Notes                                      |
| ----------------------- | ---- | ----------------------------------------------------- | ------------------------------------------ |
| `prev_loans`            | int  | Poisson(1.0)                                          | Used to scale total loan exposure          |
| `total_active_loans`    | int  | prev_loans plus Poisson(0.5)                          | Direct positive risk driver                |
| `total_loan_amount`     | int  | total_active_loans * Uniform(40000, 250000)           | Aggregate outstanding exposure             |
| `credit_util`           | float | Beta(2.2, 4.5) shifted by active loans, clipped to [0, 1] | Strongest single risk driver in the score |
| `worst_dpd`             | int  | 0 / 30 / 60 / 90 with probabilities 0.80 / 0.12 / 0.06 / 0.02 | Worst days-past-due across history    |
| `months_since_default`  | int  | Uniform integer in [12, 240)                          | Recency proxy for prior default            |

### Device and Fraud Signals

| Column                  | Type | Distribution                                  | Notes                                       |
| ----------------------- | ---- | --------------------------------------------- | ------------------------------------------- |
| `device_age_months`     | int  | Uniform integer in [6, 60)                    | Newer devices can correlate with fraud risk |
| `rooted_device`         | int  | Bernoulli(0.01)                               | Strong positive risk driver when present    |
| `apps_installed`        | int  | Poisson(35)                                   | Behavioral signal, currently unused         |
| `phone_change_count`    | int  | Poisson(0.15)                                 | Frequency of device handover                |
| `recent_address_change` | int  | Bernoulli(0.08)                               | Positive risk contributor                   |

### Loan Application

| Column             | Type        | Distribution                                                                | Notes                                       |
| ------------------ | ----------- | --------------------------------------------------------------------------- | ------------------------------------------- |
| `requested_amount` | int         | Uniform(20000, 400000)                                                       | Larger asks raise risk modestly             |
| `tenure_months`    | int         | 12 / 24 / 36 / 48 / 60 with probabilities 0.18 / 0.32 / 0.25 / 0.15 / 0.10  | Term length of the requested loan           |
| `purpose`          | categorical | personal / education / home / vehicle / business / medical                  | Treated as categorical via target encoding  |

### Target

| Column    | Type | Distribution                                  | Notes                                       |
| --------- | ---- | --------------------------------------------- | ------------------------------------------- |
| `default` | int  | Bernoulli(p_default), p clipped to [0.01, 0.95] | Generated from the logistic of the true score |

---

## Appendix B: Artifact Contracts

Both training scripts persist a self-describing dict via `joblib.dump`. The shape of that dict is the stable interface between training and inference; explanation and the dashboard both rely on it.

### `models/xgb.joblib` (from `src/train.py`)

```python
{
    "model": XGBClassifier,        # fitted classifier
    "features": list[str],          # column order expected at inference
    "protected": list[str],         # protected attributes excluded from features
}
```

### `models/lgb_rich.joblib` (from `src/train_rich.py`)

```python
{
    "model": lightgbm.Booster,      # fitted booster
    "features": list[str],          # INFERENCE_FEATURES contract
    "categorical_cols": list[str],  # subset target-encoded
    "numeric_cols": list[str],      # subset standard-scaled
    "target_encoder": TargetEncoder,# fitted on training fold only
    "scaler": StandardScaler,       # fitted on training fold only
}
```

The Streamlit application loads this artifact at `src/app_streamlit.py:31` and the SHAP utility loads it at `src/explain.py:29`. Any change to the contract must be made in lockstep across the three modules.

---

## Appendix C: SHAP Explanation Walkthrough

For a single applicant, `explain_instance(model_path, X_df, row_index=0, return_df=True)` (`src/explain.py:17`) returns a DataFrame with three columns:

| Column         | Meaning                                                           |
| -------------- | ----------------------------------------------------------------- |
| `feature`      | Feature name in the inference contract                            |
| `feature_value`| Value of that feature for the chosen row (post-preprocessing)     |
| `shap_value`   | Signed contribution of that feature to the model output           |

The DataFrame is sorted in descending order of `shap_value`, so positive (risk-increasing) contributors appear at the top and negative (risk-decreasing) contributors appear at the bottom. The sum of `shap_value` plus the model's expected value equals the raw model output for that row, which is the additivity property TreeExplainer guarantees.

The dashboard consumes this DataFrame in two ways: the head-five rows are shown as a table of top risk drivers, and a bar chart is rendered after re-sorting by absolute SHAP magnitude (`src/app_streamlit.py:146`) to surface the eight features with the largest impact regardless of sign.

---

## Appendix D: Adverse Action Notice Format

A typical notice produced by `generate_adverse_action(inst_df, top_n=3, threshold_text="High PD")` (`src/adverse_action.py:21`) reads as follows. The example uses placeholder values; the actual values come from the SHAP table for the scored applicant.

```
We regret to inform you that your loan application was not approved based on
the automated credit assessment. Primary factors affecting this decision
include:
- Credit Util: observed value 0.812 increased your assessed risk.
- Worst Dpd: observed value 60 increased your assessed risk.
- Bounced Txns: observed value 3 increased your assessed risk.
If you believe this decision is incorrect, you may provide additional
documentation such as bank statements or proof of income. You may also
request a manual review.
Note: decisions are based on probability thresholds (High PD).
```

The opening sentence anchors the notice in an automated decision (a GDPR Article 22 cue). The bulleted reasons satisfy the ECOA Regulation B requirement to disclose specific principal reasons. The closing sentence provides a manual-review path, which addresses both the GDPR Article 22 right to human intervention and the ECOA right to a statement of specific reasons within 30 days.

---

## Appendix E: Common Operations

### Retrain only the rich model after generator change

```bash
python src/synthetic_rich.py
python src/train_rich.py
```

### Rebuild both models from scratch

```bash
rm -rf models
mkdir models
python src/synthetic.py
python src/synthetic_rich.py
python src/train.py
python src/train_rich.py
```

### Inspect the rich-schema CSV

```bash
python -c "import pandas as pd; df = pd.read_csv('data/raw/synthetic_rich.csv'); print(df.shape); print(df['default'].mean()); print(df.dtypes)"
```

### Score an arbitrary applicant from a Python REPL

```python
import joblib, pandas as pd
from src.explain import explain_instance
from src.adverse_action import generate_adverse_action

artifact = joblib.load("models/lgb_rich.joblib")
row = pd.DataFrame([{
    "age": 28, "gender": "M", "employment_type": "salaried",
    "base_income": 35000, "credit_util": 0.62,
    "total_loan_amount": 180000, "tenure": 36, "purpose": "personal",
}])

inst_df = explain_instance("models/lgb_rich.joblib", row, 0, True)
print(inst_df.head())
print(generate_adverse_action(inst_df, top_n=3, threshold_text="High PD"))
```

---

## Appendix F: Glossary

- **PD (Probability of Default)**: model output in [0, 1] representing the estimated probability that the applicant will default on the requested loan within the modeled horizon.
- **AUC (Area Under the ROC Curve)**: rank-based discrimination metric, equal to the probability that the model scores a randomly chosen defaulter higher than a randomly chosen non-defaulter.
- **Brier Score**: mean squared error between predicted probabilities and binary outcomes; lower is better; sensitive to calibration as well as discrimination.
- **KS (Kolmogorov-Smirnov)**: maximum vertical distance between the cumulative distribution functions of scores for defaulters and non-defaulters; common in credit scorecards.
- **DPD (Days Past Due)**: number of days a payment is overdue; the worst DPD across an applicant's history is a strong risk feature.
- **PSI (Population Stability Index)**: distributional drift metric comparing two score or feature distributions.
- **Adverse Action**: a denial of credit, an unfavorable change in terms, or a refusal to grant credit substantially as requested; triggers FCRA and ECOA disclosure obligations.
- **FCRA**: Fair Credit Reporting Act, U.S. federal statute governing consumer reports and adverse-action notices.
- **ECOA / Regulation B**: Equal Credit Opportunity Act and its implementing regulation, requires disclosure of specific principal reasons for adverse action.
- **GDPR Article 22**: EU regulation on automated individual decision-making, including profiling.
- **EU AI Act**: EU regulation classifying credit-scoring as a high-risk AI application.
- **SHAP (SHapley Additive exPlanations)**: post-hoc explanation framework based on cooperative game theory; produces per-feature contributions whose sum equals the model output offset.
- **TreeExplainer**: SHAP variant that exploits tree structure to compute exact Shapley values in polynomial time on tree ensembles.
- **TargetEncoder**: categorical encoding scheme that replaces each level with a smoothed estimate of the target mean for that level, fitted only on training data to avoid leakage.

