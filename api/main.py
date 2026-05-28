from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from contextlib import asynccontextmanager
from typing import List
import pandas as pd
import joblib
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# changing these here updates everywhere
HIGH_RISK = 0.70
MED_RISK = 0.40

ml_model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # load once at startup so we dont reload on every request
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'model.pkl')
    ml_model['pipeline'] = joblib.load(model_path)
    logger.info('model loaded')
    yield
    ml_model.clear()

app = FastAPI(
    title="churn prediction api",
    description="predicts telecom customer churn",
    version="2.0.0",
    lifespan=lifespan
)


class CustomerInput(BaseModel):
    Age: int
    Gender: str
    Tenure: int
    MonthlyCharges: float
    ContractType: str
    TotalCharges: float
    TechSupport: str
    InternetService: str

    @field_validator('Age')
    @classmethod
    def validate_age(cls, v):
        if v < 0 or v > 120:
            raise ValueError("age must be between 0 and 120")
        return v

    @field_validator('Tenure')
    @classmethod
    def validate_tenure(cls, v):
        if v < 0:
            raise ValueError("tenure can't be negative")
        return v

    @field_validator('Gender')
    @classmethod
    def validate_gender(cls, v):
        allowed = ['Male', 'Female']
        if v not in allowed:
            raise ValueError(f"gender must be Male or Female")
        return v

    @field_validator('ContractType')
    @classmethod
    def validate_contract(cls, v):
        allowed = ['Month-to-Month', 'One-Year', 'Two-Year']
        if v not in allowed:
            raise ValueError(f"got '{v}', expected one of {allowed}")
        return v

    @field_validator('TechSupport')
    @classmethod
    def validate_techsupport(cls, v):
        if v not in ['Yes', 'No']:
            raise ValueError("TechSupport should be Yes or No")
        return v

    @field_validator('InternetService')
    @classmethod
    def validate_internet(cls, v):
        allowed = ['DSL', 'Fiber Optic', 'None']
        if v not in allowed:
            raise ValueError(f"'{v}' is not a valid internet service type")
        return v


class PredictionOutput(BaseModel):
    prediction: int
    prediction_label: str
    churn_probability: float
    risk_level: str

class BatchInput(BaseModel):
    customers: List[CustomerInput]

class BatchOutput(BaseModel):
    predictions: List[PredictionOutput]
    total: int
    high_risk_count: int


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

    try:
        input_df = pd.DataFrame([customer.model_dump()])
        prediction = int(ml_model['pipeline'].predict(input_df)[0])
        probability = float(ml_model['pipeline'].predict_proba(input_df)[0][1])
        logger.info(f"pred={prediction}, prob={probability:.4f}")
    except Exception as e:
        logger.error(f"prediction failed: {e}")
        raise HTTPException(status_code=500, detail="prediction failed")

    if probability >= HIGH_RISK:
        risk = "High"
    elif probability >= MED_RISK:
        risk = "Medium"
    else:
        risk = "Low"

    return PredictionOutput(
        prediction=prediction,
        prediction_label="Churn" if prediction == 1 else "No Churn",
        churn_probability=round(probability, 4),
        risk_level=risk
    )


@app.post("/predict/batch", response_model=BatchOutput)
def predict_batch(batch: BatchInput):
    if "pipeline" not in ml_model:
        raise HTTPException(status_code=503, detail="model not loaded")

    try:
        input_df = pd.DataFrame([c.model_dump() for c in batch.customers])
        preds = ml_model['pipeline'].predict(input_df).tolist()
        probs = ml_model['pipeline'].predict_proba(input_df)[:, 1].tolist()
    except Exception as e:
        logger.error(f"batch failed: {e}")
        raise HTTPException(status_code=500, detail="batch prediction failed")

    results = []
    for pred, prob in zip(preds, probs):
        if prob >= HIGH_RISK:
            risk = "High"
        elif prob >= MED_RISK:
            risk = "Medium"
        else:
            risk = "Low"
        results.append(PredictionOutput(
            prediction=int(pred),
            prediction_label="Churn" if pred == 1 else "No Churn",
            churn_probability=round(float(prob), 4),
            risk_level=risk
        ))

    high_risk_count = sum(1 for r in results if r.risk_level == "High")
    logger.info(f"batch: {len(results)} customers, {high_risk_count} high risk")
    return BatchOutput(predictions=results, total=len(results), high_risk_count=high_risk_count)
