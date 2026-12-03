"""Day 26 lab answers: the shared schemas behave as the contract says."""
import pytest
from pydantic import ValidationError

from shared.schemas import ChurnInput, PredictionOut

VALID = {
    "tenure_months": 5, "monthly_charges": 89.5, "support_calls": 3, "senior_citizen": False,
    "contract": "month-to-month", "internet_service": "fiber",
    "payment_method": "electronic-check", "paperless_billing": "yes",
}


def test_valid_input():
    c = ChurnInput(**VALID)
    assert c.to_model_row()["senior_citizen"] == 0


@pytest.mark.parametrize("field,value", [
    ("contract", "weekly"),
    ("internet_service", "satellite"),
    ("payment_method", "cash"),
    ("monthly_charges", -10),
    ("tenure_months", 101),
    ("support_calls", -1),
])
def test_bad_values_are_rejected(field, value):
    with pytest.raises(ValidationError) as e:
        ChurnInput(**VALID | {field: value})
    assert e.value.errors()[0]["loc"] == (field,)


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        ChurnInput(**VALID | {"customer_name": "Ravi"})


def test_text_is_normalised():
    c = ChurnInput(**VALID | {"contract": " Month to Month ", "payment_method": "ELECTRONIC_CHECK"})
    assert c.contract == "month-to-month" and c.payment_method == "electronic-check"


def test_cross_field_rule():
    with pytest.raises(ValidationError, match="without an internet plan"):
        ChurnInput(**VALID | {"internet_service": "none", "monthly_charges": 95})


@pytest.mark.parametrize("p,band,churn", [(0.1, "low", False), (0.4, "medium", False), (0.75, "high", True)])
def test_prediction_computed_fields(p, band, churn):
    out = PredictionOut(churn_probability=p, threshold=0.5, model_version="1.0.0")
    assert out.risk_band == band and out.will_churn is churn
    assert set(out.model_dump()) >= {"risk_band", "will_churn"}
