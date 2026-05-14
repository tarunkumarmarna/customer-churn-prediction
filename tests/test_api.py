import pytest
from fastapi.testclient import TestClient
import sys
import os

# add project root to path so we can import api.main
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from api.main import app

VALID_INPUT = {
    "Age": 35,
    "Gender": "Male",
    "Tenure": 5,
    "MonthlyCharges": 80.0,
    "ContractType": "Month-to-Month",
    "TotalCharges": 400.0,
    "TechSupport": "No",
    "InternetService": "Fiber Optic"
}


@pytest.fixture(scope="module")
def client():
    # lifespan (startup/shutdown) only runs inside the with block
    with TestClient(app) as c:
        yield c


def test_health_check(client):
    """health endpoint should return 200 and model_loaded true"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] == True


def test_valid_input_returns_200(client):
    """valid input should return 200 with all expected fields"""
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200

    data = response.json()
    assert "prediction" in data
    assert "prediction_label" in data
    assert "churn_probability" in data
    assert "risk_level" in data


def test_prediction_is_binary(client):
    """prediction should only be 0 or 1"""
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


def test_probability_range(client):
    """churn_probability should be between 0 and 1"""
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    prob = response.json()["churn_probability"]
    assert 0.0 <= prob <= 1.0


def test_invalid_gender_returns_422(client):
    """invalid gender value should return 422 validation error"""
    bad_input = VALID_INPUT.copy()
    bad_input["Gender"] = "Unknown"
    response = client.post("/predict", json=bad_input)
    assert response.status_code == 422


def test_invalid_contract_type_returns_422(client):
    """invalid contract type should return 422"""
    bad_input = VALID_INPUT.copy()
    bad_input["ContractType"] = "Weekly"
    response = client.post("/predict", json=bad_input)
    assert response.status_code == 422


def test_missing_field_returns_422(client):
    """missing required field should return 422"""
    incomplete = VALID_INPUT.copy()
    del incomplete["Tenure"]
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_low_risk_customer(client):
    """long tenure + two year contract should give low churn probability"""
    low_risk = {
        "Age": 45,
        "Gender": "Female",
        "Tenure": 60,
        "MonthlyCharges": 50.0,
        "ContractType": "Two-Year",
        "TotalCharges": 3000.0,
        "TechSupport": "Yes",
        "InternetService": "DSL"
    }
    response = client.post("/predict", json=low_risk)
    assert response.status_code == 200
    assert response.json()["risk_level"] != "High"
