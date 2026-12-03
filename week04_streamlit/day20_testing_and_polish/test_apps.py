"""Day 20 - Testing Streamlit apps with AppTest.

AppTest runs a Streamlit script without a browser, lets you set widget values
and press buttons, and then checks what was drawn.

Run from the repo root:
    pytest week04_streamlit/day20_testing_and_polish/test_apps.py
"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
DAY16 = ROOT / "week04_streamlit" / "day16_streamlit_basics"
DAY18 = ROOT / "week04_streamlit" / "day18_state_forms_multipage"
DAY19 = ROOT / "week04_streamlit" / "day19_ml_app"
sys.path.insert(0, str(DAY19))  # so the Day 19 pages can import model_utils


def test_basics_app_greets_user():
    at = AppTest.from_file(str(DAY16 / "app.py")).run()
    at.text_input[0].set_value("Priya").run()
    at.checkbox[0].check().run()
    assert "Hello Priya" in at.success[0].value


def test_cheat_sheet_shows_formula_for_each_model():
    at = AppTest.from_file(str(DAY16 / "cheat_sheet_app.py")).run()
    for option in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(option).run()
        assert not at.exception
        assert len(at.latex) == 1


def test_tracker_wrong_password_is_rejected():
    at = AppTest.from_file(str(DAY18 / "Home.py")).run()
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert at.session_state.authenticated is False


def test_tracker_adds_learner_after_login():
    at = AppTest.from_file(str(DAY18 / "Home.py"))
    at.session_state.authenticated = True
    at.run()
    at.text_input[0].input("Rahul")
    at.button[1].click().run()  # button[0] is "Count me", button[1] is the form submit
    assert at.session_state.learners[0]["name"] == "Rahul"


@pytest.mark.skipif(not (ROOT / "models" / "churn_pipeline.joblib").exists(), reason="train the Day 12 model first")
def test_churn_predict_page_returns_probability():
    at = AppTest.from_file(str(DAY19 / "pages" / "1_Predict.py"), default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Churn probability" in labels
    value = float(at.metric[0].value.rstrip("%")) / 100
    assert 0.0 <= value <= 1.0


@pytest.mark.skipif(not (ROOT / "models" / "churn_pipeline.joblib").exists(), reason="train the Day 12 model first")
def test_month_to_month_is_riskier_than_two_year():
    sys.path.insert(0, str(DAY19))
    from model_utils import predict_one

    base = {"tenure_months": 6, "monthly_charges": 85.0, "support_calls": 3, "senior_citizen": 0,
            "internet_service": "fiber", "payment_method": "electronic-check", "paperless_billing": "yes"}
    assert predict_one(base | {"contract": "month-to-month"}) > predict_one(base | {"contract": "two-year"})
