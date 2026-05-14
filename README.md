# Customer Churn Prediction

predicting which telecom customers are going to churn using machine learning.

**Live Demo:** [Streamlit App](https://your-app.streamlit.app) ← replace after deploy  
**API Endpoint:** [FastAPI on Render](https://your-api.onrender.com/docs) ← replace after deploy  
**Docker Image:** [Docker Hub](https://hub.docker.com/r/tarunkumarmarna/churn-api) ← replace after push

![Python](https://img.shields.io/badge/Python-3.11-blue)
![sklearn](https://img.shields.io/badge/sklearn-Pipeline-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-teal)
![Docker](https://img.shields.io/badge/Docker-containerized-blue)

---

## Problem Statement

customer churn is when customers stop using a service. retaining an existing customer costs much less than acquiring a new one. this project builds a model to identify customers likely to churn so the business can act before they leave.

---

## Dataset

- 1000 telecom customers
- 8 features: Age, Gender, Tenure, MonthlyCharges, TotalCharges, ContractType, InternetService, TechSupport
- Target: Churn (Yes/No)
- class imbalance: 88.3% churn — handled with SMOTE inside Pipeline

---

## What I Built

### v2 Upgrades (this version)
the main change from v1 was replacing standalone preprocessing with a proper sklearn Pipeline. in v1 i was fitting the scaler separately after SMOTE which can cause data leakage. the new approach puts everything — preprocessing, SMOTE, model — inside one ImbPipeline object. this also makes the FastAPI endpoint much cleaner since it just takes raw input and calls pipeline.predict().

**1. EDA**
- analysed all features against churn
- found month-to-month contract customers churn the most
- found customers without tech support churn more
- low tenure customers have higher churn risk
- class imbalance identified and visualised

**2. sklearn Pipeline + ColumnTransformer**
- StandardScaler on numeric features
- OrdinalEncoder on ContractType (Month-to-Month < One-Year < Two-Year has a natural order)
- OneHotEncoder on Gender, TechSupport (binary, drop first)
- OneHotEncoder on InternetService (no order between DSL/Fiber/None)

**3. MLflow Experiment Tracking**
- all 3 model runs logged with params + metrics
- run `mlflow ui` to view at localhost:5000

**4. 3 Model Comparison**

| Model | F1 Score | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.9277 | 0.9563 |
| Random Forest | 1.0000 | 1.0000 |
| **XGBoost** | **1.0000** | **1.0000** |

used F1 and ROC-AUC instead of accuracy — accuracy is misleading when 88% of the data is one class.

**5. SHAP Explainability**
- global beeswarm: which features matter most overall
- local waterfall: why THIS specific customer was predicted to churn
- top drivers: Contract Type → Tech Support → Tenure → Monthly Charges

**6. Streamlit App**
- input customer details → get churn probability + risk level
- SHAP waterfall plot for every individual prediction

**7. FastAPI + Docker**
- POST /predict: takes raw customer data, returns prediction + probability + risk
- GET /health: status check
- full input validation with Pydantic
- containerized with Docker, deployed on Render

**8. Pytest**
- 8 tests: valid input, binary output, probability range, invalid fields, missing fields, health check

---

## Project Structure

```
customer-churn-prediction/
├── notebooks/
│   └── modeling.ipynb         ← full ML pipeline v2
├── models/
│   ├── model.pkl              ← full ImbPipeline (preprocessing + model)
│   ├── metadata.json          ← model results
│   └── shap_importance.csv    ← global SHAP values
├── api/
│   └── main.py                ← FastAPI app
├── tests/
│   └── test_api.py            ← Pytest suite
├── images/                    ← all EDA and SHAP plots
├── customer_churn_data.csv
├── streamlit_app.py
├── Dockerfile
├── requirements.txt
└── .gitignore
```

---

## How to Run Locally

```bash
# 1. clone and install
git clone https://github.com/tarunkumarmarna/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

# 2. run notebook to generate model.pkl
jupyter notebook notebooks/modeling.ipynb

# 3. run streamlit app
streamlit run streamlit_app.py

# 4. run fastapi
uvicorn api.main:app --reload
# docs at http://localhost:8000/docs

# 5. run tests
pytest tests/ -v

# 6. view mlflow experiments
mlflow ui
# dashboard at http://localhost:5000
```

---

## Docker

```bash
# build image
docker build -t churn-api .

# run container
docker run -p 8000:8000 churn-api

# push to docker hub
docker tag churn-api tarunkumarmarna/churn-api
docker push tarunkumarmarna/churn-api
```

---

## API Usage

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "Gender": "Male",
    "Tenure": 5,
    "MonthlyCharges": 80.0,
    "ContractType": "Month-to-Month",
    "TotalCharges": 400.0,
    "TechSupport": "No",
    "InternetService": "Fiber Optic"
  }'
```

Response:
```json
{
  "prediction": 1,
  "prediction_label": "Churn",
  "churn_probability": 0.999,
  "risk_level": "High"
}
```

---

## Limitations

- dataset is synthetic (1000 rows) — perfect scores on RF and XGBoost are expected but wouldn't hold on real telecom data
- model doesn't account for seasonality or time-based patterns
- SHAP waterfall in Streamlit adds a few seconds of compute time

---

## Tech Stack

| What | Tool |
|---|---|
| Language | Python 3.11 |
| ML Pipeline | scikit-learn Pipeline + ColumnTransformer |
| Imbalance | imbalanced-learn (SMOTE) |
| Model | XGBoost |
| Experiment Tracking | MLflow |
| Explainability | SHAP |
| API | FastAPI + Uvicorn |
| Testing | Pytest |
| Containerization | Docker |
| Dashboard | Streamlit |
| Data | Pandas, NumPy |

---

**Author:** Tarun — BTech AI & Data Science, IIIT Sricity  
[LinkedIn](https://linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/tarunkumarmarna)
