from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from contextlib import asynccontextmanager
import pandas as pd
import joblib
import os

# ── load model at startup ─────────────────────────────────────────────────────
# using lifespan so model loads once when app starts, not on every request
ml_model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'model.pkl')
    ml_model['pipeline'] = joblib.load(model_path)
    print('model loaded')
    yield
    ml_model.clear()

app = FastAPI(
    title="Customer Churn Prediction API",
    description="predicts whether a telecom customer will churn based on account details",
    version="2.0.0",
    lifespan=lifespan
)

# ── input schema ──────────────────────────────────────────────────────────────
class CustomerInput(BaseModel):
    Age: int
    Gender: str
    Tenure: int
    MonthlyCharges: float
    ContractType: str
    TotalCharges: float
    TechSupport: str
    InternetService: str

    # validate categorical fields so bad inputs get caught early
    @field_validator('Gender')
    @classmethod
    def validate_gender(cls, v):
        allowed = ['Male', 'Female']
        if v not in allowed:
            raise ValueError(f"Gender must be one of {allowed}")
        return v

    @field_validator('ContractType')
    @classmethod
    def validate_contract(cls, v):
        allowed = ['Month-to-Month', 'One-Year', 'Two-Year']
        if v not in allowed:
            raise ValueError(f"ContractType must be one of {allowed}")
        return v

    @field_validator('TechSupport')
    @classmethod
    def validate_techsupport(cls, v):
        allowed = ['Yes', 'No']
        if v not in allowed:
            raise ValueError(f"TechSupport must be one of {allowed}")
        return v

    @field_validator('InternetService')
    @classmethod
    def validate_internet(cls, v):
        allowed = ['DSL', 'Fiber Optic', 'None']
        if v not in allowed:
            raise ValueError(f"InternetService must be one of {allowed}")
        return v

    @field_validator('Age')
    @classmethod
    def validate_age(cls, v):
        if v < 0 or v > 120:
            raise ValueError("Age must be between 0 and 120")
        return v

    @field_validator('Tenure')
    @classmethod
    def validate_tenure(cls, v):
        if v < 0:
            raise ValueError("Tenure cannot be negative")
        return v


# ── output schema ─────────────────────────────────────────────────────────────
class PredictionOutput(BaseModel):
    prediction: int              # 0 or 1
    prediction_label: str        # 'Churn' or 'No Churn'
    churn_probability: float     # 0.0 to 1.0
    risk_level: str              # High / Medium / Low


# ── endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": "pipeline" in ml_model
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput):
    if "pipeline" not in ml_model:
        raise HTTPException(status_code=503, detail="model not loaded")

    # build dataframe from input — pipeline handles encoding
    input_df = pd.DataFrame([customer.model_dump()])

    prediction = int(ml_model['pipeline'].predict(input_df)[0])
    probability = float(ml_model['pipeline'].predict_proba(input_df)[0][1])

    if probability >= 0.70:
        risk = "High"
    elif probability >= 0.40:
        risk = "Medium"
    else:
        risk = "Low"

    return PredictionOutput(
        prediction=prediction,
        prediction_label="Churn" if prediction == 1 else "No Churn",
        churn_probability=round(probability, 4),
        risk_level=risk
    )
