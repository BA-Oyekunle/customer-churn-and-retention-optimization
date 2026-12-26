# Customer Churn and Retention Optimization

An end-to-end data science and business intelligence project that combines customer churn prediction, behavioral segmentation, retention intervention optimization, model explainability, and financial scenario analysis.

## 1. Business Problem

Customer churn reduces recurring revenue and increases the cost of acquiring replacement customers. However, contacting every customer who might churn is not necessarily profitable.

The objective of this project is to develop a data driven retention decision framework that helps a telecommunications business:

- Identify customers with elevated churn risk.
- Understand the characteristics associated with customer churn.
- Segment customers according to behavioral and service characteristics.
- Prioritize customers for retention interventions.
- Estimate the financial value of potential retention actions.
- Evaluate intervention capacity and budget scenarios.
- Explain model predictions to support business interpretation.

The project moves beyond predicting churn to demonstrate how predictive analytics can inform customer retention decisions.

## 2. Project Objectives

1. Perform data cleaning, validation, and exploratory data analysis.
2. Develop and evaluate multiple machine learning models for churn prediction.
3. Calibrate model probabilities for downstream decision analysis.
4. Estimate customer contribution value and expected retention economics.
5. Identify customer segments using unsupervised learning.
6. Design a simulated retention experiment and evaluate its statistical results.
7. Develop a customer level intervention recommendation framework.
8. Optimize intervention selection under different budget capacities.
9. Explain model behavior using SHAP and feature importance analysis.
10. Deploy the results through an interactive Streamlit business intelligence application.

## 3. Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Statistical analysis | SciPy, Statsmodels |
| Machine learning | Scikit-learn |
| Gradient boosting | Scikit-learn Gradient Boosting |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Plotly |
| Application | Streamlit |
| Model persistence | Joblib |
| Development | Jupyter Notebook, Git |

## 4. Dataset

The project uses the IBM Telco Customer Churn dataset.

- Historical customer records: 7,043.
- Original variables: 21.
- Target variable: `Churn`.
- Historical churned customers: 1,869.
- Historical retained customers: 5,174.
- Historical churn rate: 26.54%.

The dataset contains customer demographics, account information, service subscriptions, contract details, billing information, and historical churn status.

The dataset is used for analytical and portfolio demonstration purposes.

## 5. Methodology

### 5.1 Data Cleaning and Exploratory Analysis

The initial analysis included:

- Data type validation.
- Missing-value assessment.
- Duplicate customer checks.
- Numerical and categorical variable analysis.
- Churn distribution analysis.
- Contract and payment behavior analysis.
- Statistical association analysis.

Eleven blank `TotalCharges` values associated with customers having zero tenure were converted to zero.

A key finding was that month-to-month customers had a historical churn rate of 42.71%, compared with 11.27% for one-year contracts and 2.83% for two-year contracts.

Other notable patterns included higher churn among short tenure customers and customers using electronic check payments.


### 5.2 Churn Prediction

Three classification models were developed:

- Logistic Regression.
- Random Forest.
- Gradient Boosting.

The preprocessing workflow included numerical feature scaling and categorical one-hot encoding.

Models were evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.

Gradient Boosting achieved a test accuracy of approximately 80.48%, ROC-AUC of 0.8454, and PR-AUC of 0.6640.

Logistic Regression achieved stronger churn recall at the selected classification threshold, illustrating the trade-off between identifying potential churners and limiting false positives.

Probability calibration was also evaluated to support downstream customer level economic analysis.

### 5.3 Retention Economics

The project estimates the potential financial value of retention interventions.

The expected net value framework is:

`Expected Net Value = (Churn Probability × Retention Success Probability × Customer Contribution Value) − Intervention Cost`

The illustrative financial assumptions are:

| Assumption | Value |
|---|---:|
| Remaining customer lifetime | 12 months |
| Contribution margin | 40% |
| Retention success probability | 20% |
| Intervention cost | $30 |

These assumptions are analytical inputs, not measured business outcomes.

### 5.4 Customer Segmentation

K-Means clustering was used to identify three customer segments.

The clustering process excluded customer identifiers and the churn target to avoid directly using the outcome variable in segmentation.

| Segment | Customers | Percentage | Historical Churn Rate |
|---|---:|---:|---:|
| Basic-Service, Low-Churn Customers | 1,526 | 21.67% | 7.40% |
| High-Risk, Short-Tenure Customers | 3,189 | 45.28% | 44.03% |
| Established, High-Value Customers | 2,328 | 33.05% | 15.12% |

The segments provide a basis for differentiated customer engagement and retention strategies.

### 5.5 Retention Experimentation

A simulated randomized retention experiment was designed around the high risk, short tenure segment.

The simulation compared control and treatment groups using a two-proportion statistical test.

The simulated treatment group showed a 3.48 percentage-point reduction in churn relative to the control group.

However, the statistical test returned a p-value of approximately 0.0505. At the conventional 5% significance level, the result did not provide sufficient evidence to reject the null hypothesis.

**Important:** The experiment uses simulated outcomes. It is not evidence of a real retention campaign's effectiveness.

### 5.6 Retention Intervention Optimization

A customer level recommendation framework combines:

- Calibrated churn probabilities.
- Customer contribution value.
- Estimated intervention cost.
- Expected retention success.
- Customer segment.
- Customer tenure.
- Expected net value.

The framework identifies customers whose estimated expected net value is positive and assigns an appropriate engagement recommendation.

The validation cohort contained 295 intervention eligible customers out of 1,127 assessed customers.

### 5.7 SHAP Explainability

SHAP was used to examine the contribution of individual features to Gradient Boosting model predictions.

The analysis includes:

- Global feature importance.
- Individual customer explanations.
- Positive and negative feature contributions.
- Comparison with permutation feature importance.

The SHAP values explain the underlying uncalibrated Gradient Boosting model output. They should not be interpreted directly as changes in calibrated churn probability.

### 5.8 Budget Optimization

Three intervention capacity scenarios were evaluated using the validation cohort.

| Capacity Scenario | Selected Customers | Intervention Spend | Expected Net Value |
|---|---:|---:|---:|
| 10% | 112 | $3,360 | $3,423.52 |
| 20% | 225 | $6,750 | $5,021.84 |
| 30% | 295 | $8,850 | $5,273.27 |

The 10% capacity scenario achieved the highest estimated net value per dollar spent, while the 30% scenario produced the highest total estimated net value.

The results illustrate the difference between maximizing total estimated value and maximizing investment efficiency.

These values are model-based estimates under the stated assumptions, not realized financial returns.

## 6. Streamlit Business Intelligence Application

The project includes an interactive Streamlit application with six sections.

| Section | Functionality |
|---|---|
| Executive Overview | Customer health, historical churn, risk exposure, and financial indicators |
| Churn Intelligence | Model performance, customer risk scores, and individual customer predictions |
| Customer Segmentation | Segment profiles, population distribution, and customer lookup |
| Retention Optimization | Intervention eligibility, recommendations, and customer prioritization |
| SHAP Explainability | Global and individual model explanations |
| Budget Optimization | Capacity scenarios, estimated returns, and segment allocation |

The application loads previously trained model artifacts and processed datasets. It does not retrain models when users navigate through the dashboard.

### Run the application locally

Clone the repository:

```bash
git clone <https://github.com/BA-Oyekunle/customer-churn-and-retention-optimization>
cd "Customer Churn and Retention Optimization"
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
python -m streamlit run app/Home.py
```

The application will open in your browser.

### Project Structure

```text
Customer Churn and Retention Optimization/
│
├── app/
│   ├── Home.py
│   ├── pages/
│   │   ├── 1_Churn_Intelligence.py
│   │   ├── 2_Customer_Segmentation.py
│   │   ├── 3_Retention_Optimization.py
│   │   ├── 4_SHAP_Explainability.py
│   │   └── 5_Budget_Optimization.py
│   └── utils/
│       ├── data_loader.py
│       ├── model_loader.py
│       └── metrics.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│   └── figures/
│
├── src/
│
├── requirements.txt
└── README.md
```

## 7. Important Analytical Limitations

The results should be interpreted within the following limitations:

1. The dataset contains historical churn labels, not observed future retention outcomes.
2. Retention success probability, contribution margin, customer lifetime, and intervention costs are assumed values.
3. The retention experiment uses simulated outcomes rather than real customer treatment data.
4. Model selection and threshold analysis involved repeated validation-set comparisons. The validation results may therefore be optimistic.
5. Customer-level economic estimates are scenario-based and should be tested against real business data before operational deployment.
6. The application distinguishes the full historical customer population of 7,043 from the validation cohort of 1,127 used for customer-level prediction and intervention analysis.

## 8. Potential Future Improvements

- Validate the framework using real retention campaign outcomes.
- Introduce customer-level lifetime value estimation.
- Evaluate cost-sensitive learning and alternative probability calibration methods.
- Test intervention-specific treatment effects.
- Implement temporal validation to assess model performance over time.
- Integrate live customer data through a secure API.
- Monitor model drift and prediction quality.
- Develop a production experimentation framework for measuring incremental retention impact.

## 9. Conclusion

Customer Churn and Retention Optimization demonstrates an end-to-end data science workflow that connects predictive modeling with customer intelligence and business decision-making.

Rather than stopping at churn classification, the project combines machine learning, customer segmentation, explainable AI, retention experimentation, and budget optimization in an interactive business intelligence application.

The central objective is to demonstrate how data science can help organizations move from identifying customers at risk of churn to making more informed, economically grounded retention decisions.
