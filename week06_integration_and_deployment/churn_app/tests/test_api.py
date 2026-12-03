"""Day 27: API tests. The model is loaded for real, so these also catch a broken model file."""
import pytest
from fastapi.testclient import TestClient

from api.main import app

CUSTOMER = {
    "tenure_months": 3, "monthly_charges": 95.0, "support_calls": 4, "senior_citizen": True,
    "contract": "month-to-month", "internet_service": "fiber",
    "payment_method": "electronic-check", "paperless_billing": "yes",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs the lifespan, so the model gets loaded
        yield c


@pytest.fixture(scope="module")
def headers(client):
    token = client.post("/auth/token", data={"username": "demo", "password": "demo-password"}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_requires_token(client):
    assert client.post("/predict", json=CUSTOMER).status_code == 401


def test_wrong_password(client):
    assert client.post("/auth/token", data={"username": "demo", "password": "nope"}).status_code == 401


def test_predict_returns_valid_probability(client, headers):
    r = client.post("/predict", json=CUSTOMER, headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_band"] in {"low", "medium", "high"}


def test_long_contract_lowers_risk(client, headers):
    risky = client.post("/predict", json=CUSTOMER, headers=headers).json()["churn_probability"]
    safe = client.post("/predict", json=CUSTOMER | {"contract": "two-year", "tenure_months": 60},
                       headers=headers).json()["churn_probability"]
    assert safe < risky


def test_validation_error_shape(client, headers):
    r = client.post("/predict", json=CUSTOMER | {"contract": "weekly"}, headers=headers)
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"
    assert r.json()["detail"][0]["field"] == "contract"


def test_model_info(client, headers):
    info = client.get("/model/info", headers=headers).json()
    assert info["version"] and "test_roc_auc" in info["metrics"]


def test_batch_scores_good_rows_and_reports_bad_ones(client, headers):
    csv = (
        "customer_id,tenure_months,monthly_charges,support_calls,senior_citizen,contract,"
        "internet_service,payment_method,paperless_billing\n"
        "C1,3,95,4,1,month-to-month,fiber,electronic-check,yes\n"
        "C2,60,45,0,0,two-year,dsl,credit-card,no\n"
        "C3,10,70,1,0,weekly,fiber,credit-card,yes\n"
    )
    r = client.post("/predict/batch", files={"file": ("customers.csv", csv, "text/csv")}, headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["rows_received"] == 3 and body["rows_scored"] == 2
    assert body["errors"][0]["row"] == 3 and "contract" in body["errors"][0]["errors"][0]
    assert [p["customer_id"] for p in body["predictions"]] == ["C1", "C2"]


def test_batch_rejects_non_csv(client, headers):
    r = client.post("/predict/batch", files={"file": ("x.txt", "hello", "text/plain")}, headers=headers)
    assert r.status_code == 415
