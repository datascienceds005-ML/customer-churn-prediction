# 📡 Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b)
![License](https://img.shields.io/badge/License-MIT-yellow)

> Telecom customer churn prediction with **XGBoost**, **SHAP explainability**, and an interactive **Streamlit dashboard**. Predicts which customers are at risk of cancelling and explains *why* — enabling data-driven retention strategies.

## 📊 Results

| Model | F1 | ROC-AUC | Recall | Precision |
|-------|-----|---------|--------|-----------|
| Logistic Regression | ~0.58 | ~0.83 | ~0.78 | ~0.47 |
| Random Forest | ~0.62 | ~0.86 | ~0.72 | ~0.55 |
| XGBoost | ~0.64 | ~0.87 | ~0.74 | ~0.57 |

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt
python src/models/train.py
streamlit run app/streamlit_app.py
```

## 🔬 Engineered Features

| Feature | Description | Business Value |
|---------|-------------|----------------|
| `ServiceCount` | Number of active services | Higher = less likely to churn |
| `CLV` | Tenure × Monthly Charges | Lifetime value estimate |
| `ContractRisk` | Month-to-month=3, 1yr=2, 2yr=1 | Contract churn risk score |
| `LoyaltyScore` | Tenure bucket 1–4 | Customer loyalty tier |
| `DigitalRisk` | Paperless + e-check flag | Digital payment churn signal |
| `IsFiberOptic` | Fiber optic binary flag | Highest churn internet type |
| `SeniorNoSupport` | Senior + no tech support | Vulnerable segment flag |

## 👤 Author

**Darsh Kumar** — B.Tech Data Science
