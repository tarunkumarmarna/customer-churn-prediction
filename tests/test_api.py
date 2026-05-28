import pytest
from fastapi.testclient import TestClient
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
    # lifespan only triggers inside the with block
    with TestClient(app) as c:
        yield c


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] == True


def test_valid_input_returns_200(client):
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "prediction_label" in data
    assert "churn_probability" in data
    assert "risk_level" in data


def test_prediction_is_binary(client):
    response = client.post("/predict", json=VALID_INPUT)
    assert response.json()["prediction"] in [0, 1]


def test_probability_range(client):
    prob = client.post("/predict", json=VALID_INPUT).json()["churn_probability"]
    assert 0.0 <= prob <= 1.0


def test_invalid_gender(client):
    bad = {**VALID_INPUT, "Gender": "Unknown"}
    assert client.post("/predict", json=bad).status_code == 422


def test_invalid_contract_type(client):
    bad = {**VALID_INPUT, "ContractType": "Weekly"}
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_field(client):
    bad = VALID_INPUT.copy()
    del bad["Tenure"]
    assert client.post("/predict", json=bad).status_code == 422


def test_low_risk_customer(client):
    # long tenure + two year contract should not be high risk
    low_risk = {
        "Age": 45, "Gender": "Female", "Tenure": 60,
        "MonthlyCharges": 50.0, "ContractType": "Two-Year",
        "TotalCharges": 3000.0, "TechSupport": "Yes", "InternetService": "DSL"
    }
    response = client.post("/predict", json=low_risk)
    assert response.status_code == 200
    assert response.json()["risk_level"] != "High"


def test_invalid_age(client):
    bad = {**VALID_INPUT, "Age": -1}
    assert client.post("/predict", json=bad).status_code == 422


def test_invalid_tenure(client):
    bad = {**VALID_INPUT, "Tenure": -5}
    assert client.post("/predict", json=bad).status_code == 422
