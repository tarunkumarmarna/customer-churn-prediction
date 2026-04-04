# Customer Churn Prediction System

![CI](https://github.com/YOUR_USERNAME/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Flask](https://img.shields.io/badge/API-Flask-black)
![Render](https://img.shields.io/badge/deployed-Render-46E3B7)

> **Live Demo:** [Add your Render URL here after deployment]  
> **API Base URL:** `https://your-app.onrender.com`

An end-to-end ML system to predict customer churn — with a **Flask REST API**, clean web frontend, SMOTE balancing, SHAP explainability, Docker containerisation, and CI/CD via GitHub Actions.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/predict` | Single customer prediction |
| POST | `/api/predict/batch` | Batch CSV prediction |

**Example — Single Prediction:**
```bash
curl -X POST https://your-app.onrender.com/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Age":35,"Gender":"Male","Tenure":12,"MonthlyCharges":70.0,
       "ContractType":"Month-to-Month","TotalCharges":840.0,
       "TechSupport":"No","InternetService":"Fiber Optic"}'
```

**Response:**
```json
{
  "status": "success",
  "data": {
    "prediction": "Yes",
    "probability": 99.5,
    "risk_level": "High"
  }
}
```

---

## Model Results

| Model | F1 Score | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.9349 | 0.9560 |
| **Random Forest** | **1.0000** | **1.0000** |
| XGBoost | 1.0000 | 1.0000 |

**Top churn drivers (SHAP):** Contract Type → Tech Support → Tenure

---

## Project Structure

```
customer-churn-prediction/
├── app/
│   ├── app.py               ← Flask app + REST API routes
│   └── templates/           ← HTML pages (base, index, predict, batch)
├── notebooks/
│   └── modeling.ipynb       ← Full ML pipeline
├── src/
│   └── pipeline.py          ← Reusable ChurnPipeline class
├── models/                  ← Saved artifacts (auto-generated)
├── .github/workflows/
│   └── ci.yml               ← GitHub Actions CI
├── customer_churn_data.csv
├── Dockerfile
├── render.yaml              ← One-click Render deployment
└── requirements.txt
```

---

## Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

pip install -r requirements.txt

# Run the notebook first to generate model artifacts
jupyter notebook notebooks/modeling.ipynb

# Start Flask server
python app/app.py
# Open http://localhost:5000
```

## Run with Docker

```bash
docker build -t churn-app .
docker run -p 5000:5000 churn-app
# Open http://localhost:5000
```

---

## Deploy to Render (Free)

1. Push repo to GitHub
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your repo → Render auto-detects `render.yaml`
4. Click **Deploy** — live in ~3 minutes

---

## ML Approach

- **Problem with accuracy:** 88% churn rate means naive accuracy is misleading — used F1 + ROC-AUC instead
- **SMOTE:** Fixes class imbalance on training set only — test set untouched
- **SHAP:** Explains each prediction — contract type and tech support are the biggest drivers
- **REST API:** Wraps the model so any app (mobile, web, dashboard) can call it via HTTP

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| ML | scikit-learn, XGBoost |
| Imbalance | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Backend | Flask + Gunicorn |
| Frontend | Bootstrap 5 + vanilla JS |
| Deployment | Render / Docker |
| CI/CD | GitHub Actions |

---

## Author

**Tarun** — BTech AI & Data Science, IIIT Sricity  
[LinkedIn](https://linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/YOUR_USERNAME)
