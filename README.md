# Customer Churn Prediction

An end-to-end Machine Learning project to predict customer churn for a telecom company.

**Live Demo:** *(deploy to Streamlit Cloud and paste link here)*

---

## Problem Statement

Customer churn is when customers stop using a service. Retaining an existing customer costs much less than acquiring a new one. This project builds a model to identify customers who are likely to churn — so the business can take action before they leave.

---

## Dataset

- 1000 telecom customers
- 10 features: Age, Gender, Tenure, MonthlyCharges, TotalCharges, ContractType, InternetService, TechSupport
- Target: Churn (Yes/No)
- **Key issue found:** 88.3% of customers churned — heavily imbalanced dataset

---

## What I Did

**1. Exploratory Data Analysis**
- Analysed all features against churn
- Found that Month-to-Month contract customers churn the most
- Found that customers without Tech Support churn more
- Low tenure customers have higher churn risk
- Identified and visualised the class imbalance problem

**2. Preprocessing**
- Filled missing InternetService values
- Encoded categorical columns
- One-hot encoded InternetService

**3. Handling Class Imbalance — SMOTE**
- Dataset had 883 churn vs 117 no-churn
- Used SMOTE to balance the training data
- Applied SMOTE only on training set — test set left untouched

**4. Model Training — 3 Models Compared**

| Model | F1 Score | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.9349 | 0.9560 |
| Random Forest | 1.0000 | 1.0000 |
| **XGBoost** | **1.0000** | **1.0000** |

Used F1 Score and ROC-AUC instead of accuracy — because accuracy is misleading on imbalanced data.

**5. Final Model — XGBoost**
- Both Random Forest and XGBoost achieved the same score
- Selected XGBoost as it is the industry standard for tabular data

**6. SHAP Explainability**
- Used SHAP to understand which features drive churn predictions
- Top drivers: Contract Type → Tech Support → Tenure → Monthly Charges

**7. Streamlit Dashboard**
- Built an interactive web app where anyone can enter customer details and get a churn prediction

---

## Project Structure

```
customer-churn-prediction/
├── notebooks/
│   └── modeling.ipynb        ← full ML pipeline
├── models/
│   ├── model.pkl             ← trained XGBoost model
│   ├── scaler.pkl            ← StandardScaler
│   ├── feature_cols.pkl      ← feature names
│   ├── metadata.json         ← model results
│   └── shap_importance.csv   ← SHAP values
├── customer_churn_data.csv
├── streamlit_app.py          ← interactive dashboard
└── requirements.txt
```

---

## How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook first to generate model files
jupyter notebook notebooks/modeling.ipynb

# 4. Run the Streamlit app
streamlit run streamlit_app.py
```

---

## Key Learnings

- Accuracy is not a good metric for imbalanced datasets
- SMOTE must be applied only on training data, never on test data
- SHAP helps explain model predictions in business terms
- XGBoost outperforms simpler models on tabular data

---

## Tech Stack

| What | Tool |
|---|---|
| Language | Python 3.11 |
| ML Models | scikit-learn, XGBoost |
| Imbalance | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Dashboard | Streamlit |
| Data Analysis | Pandas, NumPy, Matplotlib, Seaborn |

---

**Author:** Tarun — BTech AI & Data Science, IIIT Sricity  
[LinkedIn](https://linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/YOUR_USERNAME)

---

## Visualizations

### Churn Distribution
![Churn Distribution](images/churn_distribution.png)

### Churn Rate by Contract Type
![Contract Type](images/churn_by_contract.png)

### Before vs After SMOTE
![SMOTE](images/smote_comparison.png)

### ROC Curves — All Models
![ROC Curves](images/roc_curves.png)

### SHAP Feature Importance
![SHAP](images/shap_importance.png)
