# American Express — Second-Look Lending

**Break Through Tech AI Studio | Team AMEX 1A | Fall 2026**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)

We developed a credit-risk prediction and lending decision framework to expand access to credit for applicants with limited credit histories while balancing profitability and default risk. Our approach combines machine learning, probability calibration, and an inclusion-aware lending policy.

[**Live Streamlit Demo**](https://amex-1a.streamlit.app/) | [Challenge Project Overview](Challenge-Project-Overview.md) | [Development Branches](https://github.com/Break-Through-Tech/American-Express-1A-second-look-lending/branches)

## 👥 Team Members

| Name | GitHub Handle | Contribution |
| --- | --- | --- |
| Faith Akanbi | [@fakanbi](https://github.com/fakanbi) | Handled outlier analysis ([#14](../../pull/14)), logistic regression model ([#28](../../pull/28)), and final presentation preparation. |
| Justin Chan | [@JChan135](https://github.com/JChan135) | Aggregated and joined tables ([#10](https://github.com/Break-Through-Tech/American-Express-1A-second-look-lending/pull/10)), started feature engineering ([#16](https://github.com/Break-Through-Tech/American-Express-1A-second-look-lending/pull/16)), XGBoost Model ([#25](https://github.com/Break-Through-Tech/American-Express-1A-second-look-lending/pull/25)), and final presentation preparation. |
| Sam He | [@jiakuanghe](https://github.com/jiakuanghe) | Masked categorical value processing ([#13](../../pull/13)), feature engineering ([#16](../../pull/16)), Streamlit application development, model deployment and prediction validation ([#26](../../pull/26)), and final presentation preparation. |
| Sharon Benard |[@SharonBenard](https://github.com/SharonBenard)|Handled random forest model ([#27](../../pull/27)) and final presentation preparation.  |
| Eric Le | [@eric134](https://github.com/eric134) | Visualized correlations with heatmap ([#15](../../pull/15)), and final presentation preparation. |
| Aryan Patel | [@aryanpatel142006](https://github.com/aryanpatel142006) | Created the final presentation deck. Ran model-ceiling experiments comparing tuned XGBoost, LightGBM, an ensemble and segment models on extended feature sets, with random-split and leakage checks, and added SHAP explainability for the deployed model ([#29](../../pull/29)). |
| Dana Hammouri | | |
| Arshiya Sharma | | |
| Clare Luo | | |

## 🎯 Project Highlights

- Processed approximately 1.2 million synthetic loan applications across eight relational tables and constructed a modeling dataset with 92 features.
- Evaluated logistic regression, random forest, and XGBoost using chronological data splits. XGBoost achieved an overall ROC-AUC of 0.769 and log loss of 0.394, outperforming the logistic regression baseline on both metrics.
- Reduced the inclusion gap from 37.1 percentage points to approximately zero while increasing simulated expected profit from $63.1M to $64.6M on the latest eight labeled weeks.
- Improved the Inclusive Profit Score by approximately 8.7% relative to the naïve lending policy, as reported in our final presentation.
- Increased the thin-file approval rate from 35.8% to 72.7% on the held-out test file.
- Deployed the XGBoost model and lending policy through an interactive Streamlit application supporting individual and batch predictions.

## 👩‍💻 Setup and Installation

### Try the application online

Visit [amex-1a.streamlit.app](https://amex-1a.streamlit.app/). No local installation or training dataset is required to explore the built-in synthetic applicants.

### Run the Streamlit application locally

Clone the deployment branch, which contains the exported model and policy artifacts:

```bash
git clone --branch feature/streamlit-deployment https://github.com/Break-Through-Tech/American-Express-1A-second-look-lending.git
cd American-Express-1A-second-look-lending
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r app/requirements.txt
python3 -m streamlit run app/app.py
```

On Windows, activate the virtual environment using `.venv\Scripts\activate` instead. Open the local URL printed by Streamlit (typically `http://localhost:8501`).

The application uses Python, Streamlit, pandas, NumPy, scikit-learn, and XGBoost. The deployment dependency file pins XGBoost to version 3.4.1.

### Access the data and modeling notebooks

1. See the [Challenge Project Overview](Challenge-Project-Overview.md) for dataset access instructions and supporting documentation. Access may require authorization.
2. Check out the relevant development branch below and inspect its notebooks for data paths and model-specific dependencies.
3. Build the modeling table from the relational data before running the corresponding training and evaluation notebook. The deployed app instead uses the exported model and does not require retraining.

### Repository Structure and Development Branches

Our team developed preprocessing, modeling, and deployment components in parallel using separate Git branches and pull requests. Not all development branches have been merged into `main`.

| Branch | Purpose | Pull Request |
| --- | --- | --- |
| [`main`](../../tree/main) | Project documentation and shared repository | — |
| [`feature/join-tables`](../../tree/feature/join-tables) | Relational table integration | [#10](../../pull/10) |
| [`feature/missing-data`](../../tree/feature/missing-data) | Missing-value analysis and processing | [#11](../../pull/11) |
| [`feature/masked-values-processing`](../../tree/feature/masked-values-processing) | Masked categorical feature processing | [#13](../../pull/13) |
| [`outliers`](../../tree/outliers) | Outlier analysis | [#14](../../pull/14) |
| [`feature/correlations`](../../tree/feature/correlations) | Feature correlation analysis | [#15](../../pull/15) |
| [`feature/feature-engineering`](../../tree/feature/feature-engineering) | Feature engineering | [#16](../../pull/16) |
| [`add-xgboost-notebooks`](../../tree/add-xgboost-notebooks) | XGBoost modeling notebooks | [#25](../../pull/25) |
| [`feature/streamlit-deployment`](../../tree/feature/streamlit-deployment) | XGBoost inference and Streamlit deployment | [#26](../../pull/26) |
| [`feature/random-forest`](../../tree/feature/random-forest) | Random forest modeling | [#27](../../pull/27) |
| [`Linear-Regression-Model`](../../tree/Linear-Regression-Model) | Regression modeling branch (repository branch name) | [#28](../../pull/28) |
| [`LightGBM`](../../tree/LightGBM) | LightGBM development branch | — |
| [`feature/model-experiments`](../../tree/feature/model-experiments) | Model-ceiling experiments and SHAP explainability | [#29](../../pull/29) |

The deployment branch includes the following files:

```text
app/
├── app.py                  # Streamlit interface and inference
├── policy.json             # Feature order, calibration and approval cutoffs
├── requirements.txt       # Application dependencies
├── sample_applicants.csv   # Six synthetic example applicants
└── xgboost_model.json      # Exported trained model
```

## 🏗️ Project Overview

This project was completed through the Break Through Tech AI Studio program in collaboration with American Express.

Traditional credit-risk models may struggle to evaluate applicants with limited credit histories. These applicants can face rejection even when they would have repaid their loans, limiting access to financial opportunities and potentially excluding profitable customers.

Our project addresses two related tasks:

1. **Prediction:** Estimate each applicant's probability of default (PD) using engineered features and improve upon a logistic regression baseline.
2. **Decision:** Convert predicted risk into an approval or decline decision that balances simulated profitability with access to credit for thin-file applicants.

For this dataset, thin-file applicants are defined as those with no credit-bureau records and account for approximately 30% of applicants. Established applicants have existing bureau records.

The challenge assumes a gain of $2,000 for a repaid loan and a loss of $8,000 for a defaulted loan, giving a break-even PD of 20% under the simplified cost model. We also measure the inclusion gap: the approval rate among established applicants who would repay minus the approval rate among thin-file applicants who would repay.

## 📊 Data Exploration

### Dataset

The project uses synthetic data provided for the American Express challenge, designed to resemble credit-bureau and lending records. Approximately one million applications have labels across weeks 0–91, with an additional 200,000 held-out applications across weeks 92–107.

Eight relational tables were combined using `case_id` to produce one row per applicant.

| Depth | Tables | Processing |
| --- | --- | --- |
| 0 | `base`, `static_0`, `static_cb_0` | Direct applicant-level joins |
| 1 | `person_1`, `credit_bureau_a_1`, `applprev_1`, `tax_registry_a_1` | Aggregate multiple records per applicant before joining |
| 2 | `credit_bureau_a_2` | Aggregate monthly contract records before applicant-level aggregation |

See the [Challenge Project Overview](Challenge-Project-Overview.md) for the original dataset documentation and access instructions.

### Data Preprocessing and Feature Engineering

- Filled selected count features with zero for thin-file applicants while preserving missing severity values as `NaN`.
- Added four missing-value indicators; tree models handle missing values natively, while logistic regression uses median imputation.
- Encoded masked categorical variables into 19 binary indicators.
- Screened 25 features for outliers using the interquartile range (IQR). Plausible right-skewed financial values were retained.
- Identified eight highly correlated aggregate feature pairs for further review.
- Created applicant-level features representing credit exposure, payment burden, prior borrowing, income consistency, overdue balances, employment and credit-history availability.

The resulting model input contains 92 features.

### Key EDA Finding: Temporal Risk Drift

Across the labeled weeks, the thin-file default rate fell from approximately 32% to 19%, while the established-applicant default rate remained near 16%. Models trained on earlier observations therefore tended to overestimate thin-file risk in later periods. This motivated chronological validation and group-specific probability calibration.

## 🧠 Model Development

### Chronological Data Split

| Split | Application weeks | Approximate applications |
| --- | --- | ---: |
| Training | 0–73 | 800,000 |
| Validation | 74–91 | 196,000 |
| Held-out test | 92–107 | 200,000 |

We used chronological rather than random splitting to reflect the practical setting of predicting future applicants from historical data. Model experiments were also repeated across multiple time periods.

### Model Comparison

| Model | Overall ROC-AUC | Thin-file ROC-AUC | Log Loss | Brier Score |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.761 | 0.712 | 0.400 | 0.125 |
| Random Forest | 0.767 | 0.711 | — | — |
| XGBoost (deployed) | 0.769 | 0.711 | 0.394 | — |

The table summarizes results reported in the final presentation; evaluation windows are not necessarily identical for every reported value. Both tree models achieved a fold AUC of 0.777. A dash indicates a metric not reported in the presentation.

- **Logistic regression:** Standardized features and regularization (`C = 0.01`) provided an interpretable baseline.
- **Random forest:** A 100-tree model tuned through randomized search, with correction-factor and isotonic calibration experiments.
- **XGBoost:** Gradient-boosted trees with early stopping at 88 trees. Selected for deployment because of its overall predictive performance, lower log loss than the baseline, compact model size, and native handling of missing values.

The models achieved similar discrimination for thin-file applicants, suggesting that calibration and lending policy design were more important to inclusion outcomes than switching model families alone.

### Probability Calibration

To address temporal risk drift, we estimated a thin-file correction factor using the ratio of observed to predicted default rates. The factor was approximately 0.77 on early validation weeks and was refitted to approximately 0.73 for deployment.

On a later validation window, the thin-file Brier score improved from 0.150 to 0.144, and overall AUC improved from 0.767 to 0.771 after calibration.

### Lending Decision Policy

The simplified expected profit for approving a loan with default probability `p` is:

```text
Expected profit = 2,000 × (1 − p) − 8,000 × p
                = 2,000 − 10,000 × p
```

Our experimental policy uses the raw XGBoost PD for established applicants and a calibrated score for thin-file applicants:

| Applicant group | Policy score | Approval cutoff |
| --- | --- | ---: |
| Established | Raw PD | 20% |
| Thin-file | Raw PD × approximately 0.73 | 26% |

The 26% thin-file cutoff is an experimental inclusion-aware policy choice, not the break-even threshold of the cost model.

We evaluate the policy using the Inclusive Profit Score (IPS):

```text
IPS = Simulated profit − λ × Inclusion gap (percentage points)
λ = $100,000 per percentage point
```

## 📈 Results & Key Findings

### Lending Policy Comparison

Results from the latest eight labeled weeks (84–91), covering approximately 87,000 applications:

| Metric | Naïve policy | Proposed policy |
| --- | ---: | ---: |
| Simulated expected profit | $63.1M | $64.6M |
| Inclusion gap | 37.1 pp | ~0 pp |
| Inclusive Profit Score | $59.4M | $64.6M |
| Thin-file repayers approved | 41.0% | 78.1% |
| Established repayers approved | 78.1% | 78.1% |

The proposed policy improved simulated expected profit by $1.5M and the Inclusive Profit Score by approximately 8.7%, while substantially reducing the inclusion gap on this validation window.

### Held-out Test File

On the approximately 200,000 held-out applications, the final policy increased thin-file approvals from 35.8% to 72.7%, compared with a 71.0% approval rate for established applicants. The final presentation also reports an increase in the default-rate measure among approved loans from 8.0% to 9.6%; because held-out labels were hidden, this should not be interpreted as an independently verified realized default rate.

These results illustrate the trade-off between inclusion, risk, and profitability. The reported financial results are simulations on challenge data, not realized American Express business outcomes. Near-parity on the selected inclusion metric does not establish fairness across all populations or compliance with lending regulations.

### Model Ceiling Experiments

To test whether a higher AUC was reachable, we compared the deployed setup with extended and categorical feature sets (188 features in total), tuned XGBoost, tuned LightGBM, an ensemble, and separate models for thin-file and established applicants. On the chronological split, the best result (0.7696) was only 0.0006 above the deployed model (0.7690). A random split scored about 0.778, and adding time columns as features raised it to 0.780. In both cases the gain came entirely from thin-file applicants, whose risk drifts over time, so neither would hold for future applicants. Details and code: [`experiments/`](experiments/).

### Explainability (SHAP)

[`notebooks/shap_explainability.ipynb`](notebooks/shap_explainability.ipynb) explains the deployed model with SHAP. The bureau risk-assessment score and the masked education category account for about 82% of total feature influence. Thin-file applicants have no bureau score, so for them education carries 54% of the explanation, compared with 31% for established applicants. Missing bureau history adds risk on its own: it accounts for about half of the thin-file overestimate that our × 0.73 calibration corrects.

![Top features by applicant group](notebooks/figures/shap_by_group.png)

## 🖥️ Model Deployment & Live Demo

**Try the application:** [https://amex-1a.streamlit.app/](https://amex-1a.streamlit.app/)

We deployed our trained XGBoost model on Streamlit Community Cloud, together with the feature schema, thin-file calibration factor, and approval thresholds used in the modeling workflow.

### Application Features

- **Single applicant:** Select one of six synthetic applicants or use the random applicant button.
- **Batch CSV:** Upload a CSV containing the required engineered features. The application validates the required columns and restores the training feature order before inference. The bundled `app/sample_applicants.csv` can be used as an example input.
- **Prediction outputs:** View the raw probability of default, calibrated policy score, and simulated approve/decline decision.

For example, a synthetic thin-file applicant with a raw PD of 50.6882% receives a calibrated policy score of 37.1153% and a simulated decline because the score exceeds the 26% approval cutoff.

### Deployment and Validation

Streamlit Community Cloud requires repository administration permissions for deployment. To address this constraint, the application was deployed through a [personal fork maintained by Sam He](https://github.com/jiakuanghe/American-Express-1A-second-look-lending), while the deployment code is available in the team's [deployment branch](../../tree/feature/streamlit-deployment) and [PR #26](../../pull/26).

All six sample predictions matched the corresponding notebook outputs during project validation. Batch testing returned four simulated approvals and two declines.

> This application is an educational prototype using synthetic examples. It is not intended for real-world credit decisions. Do not upload personal or confidential financial information.

<!-- Optional: upload an application screenshot to assets/streamlit-demo.png and uncomment the following line.
![Streamlit application preview](assets/streamlit-demo.png)
-->

## 🚀 Next Steps

- Explore LightGBM and self-attention models to capture additional feature interactions.
- Introduce an explicit maximum default-rate constraint when optimizing the approval policy.
- Monitor temporal risk drift and recalibrate thin-file scores as new labeled data becomes available.
- Evaluate policy robustness on additional time periods and broader fairness measures before considering real-world use.

## 📝 License

The project license is pending confirmation and approval from the Challenge Advisor. Dataset access and usage remain subject to the applicable challenge requirements.

## 📄 References

- [American Express Second-Look Lending Challenge — Project Overview](Challenge-Project-Overview.md)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Streamlit Community Cloud — GitHub Connection and Permissions](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account)

## 🙏 Acknowledgements

We thank our Challenge Advisor, **Saurabh Gupta (American Express)**, our AI Studio Coach, **Swagath Babu (Break Through Tech)**, and our mentors for their guidance and support throughout the project.

We also thank American Express and Break Through Tech for the opportunity to work on this applied machine learning challenge and explore responsible, inclusive lending strategies.
