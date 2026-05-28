# customer churn prediction

built a model to predict which telecom customers are likely to churn. trained on 1000 customers, deployed as a streamlit app and a REST API.

**live demo:** [streamlit app](https://your-app.streamlit.app)  
**api docs:** [fastapi on render](https://your-api.onrender.com/docs)  
**docker:** [docker hub](https://hub.docker.com/r/tarunkumarmarna/churn-api)

![Tests](https://github.com/tarunkumarmarna/customer-churn-prediction/actions/workflows/test.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-teal)

---

## what i built

**dataset:** 1000 telecom customers, 8 features, target = churn (yes/no). class imbalance of 88.3% handled with SMOTE.

**the main thing i learned:** in v1 i was fitting the scaler separately after SMOTE which causes data leakage. rebuilt everything as an ImbPipeline so preprocessing, SMOTE, and the model are one object. this also made the API cleaner — just takes raw input and calls pipeline.predict().

### EDA findings
- month-to-month contract customers churn the most
- customers without tech support churn more
- low tenure = higher churn risk

### pipeline
- StandardScaler on numeric features
- OrdinalEncoder on ContractType — has a natural order (month-to-month < one-year < two-year)
- OneHotEncoder on Gender, TechSupport, InternetService

### models compared

| model | f1 | roc-auc |
|---|---|---|
| logistic regression | 0.9277 | 0.9563 |
| random forest | 1.0000 | 1.0000 |
| **xgboost** | **1.0000** | **1.0000** |

used f1 and roc-auc instead of accuracy since 88% of the data is one class — accuracy would be misleading. perfect scores are expected on this synthetic dataset, ran 5-fold CV and scores were consistent across all folds.

### other stuff
- **mlflow** — tracked all 3 runs with params and metrics
- **shap** — beeswarm shows which features matter most overall, waterfall shows why one specific customer got their prediction. top drivers: contract type → tech support → tenure → monthly charges
- **fastapi** — single and batch prediction endpoints, pydantic validation on all inputs
- **tests** — 10 pytest tests: valid input, probability range, all field validators, missing field, edge cases
- **docker** — containerized and pushed to docker hub

---

## project structure

```
customer-churn-prediction/
├── api/
│   └── main.py
├── models/
│   ├── model.pkl
│   ├── metadata.json
│   └── shap_importance.csv
├── notebooks/
│   └── modeling.ipynb
├── tests/
│   └── test_api.py
├── images/
├── .github/
│   └── workflows/
│       └── test.yml
├── streamlit_app.py
├── Dockerfile
├── requirements.txt
└── conftest.py
```

---

## running locally

```bash
git clone https://github.com/tarunkumarmarna/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

# run notebook first to generate model.pkl
jupyter notebook notebooks/modeling.ipynb

# streamlit
streamlit run streamlit_app.py

# api
uvicorn api.main:app --reload
# docs at http://localhost:8000/docs

# tests
pytest tests/ -v

# mlflow
mlflow ui
```

---

## docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## api example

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

```json
{
  "prediction": 1,
  "prediction_label": "Churn",
  "churn_probability": 0.999,
  "risk_level": "High"
}
```

---

## limitations

- synthetic dataset of 1000 rows — perfect scores wouldn't hold on real telecom data
- no time-based features
- shap adds a couple seconds per prediction in the app

---

## stack

python 3.11 · xgboost · scikit-learn · imbalanced-learn · shap · mlflow · fastapi · streamlit · docker · pytest

---

**tarun** — btech ai & data science, iiit sricity  
[linkedin](https://linkedin.com/in/YOUR_PROFILE) · [github](https://github.com/tarunkumarmarna)
