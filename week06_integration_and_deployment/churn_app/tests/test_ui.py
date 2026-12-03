"""Day 28: test the Streamlit pages against the API without a browser or a server.

The API client normally calls the network with `requests`. Here we point it
at FastAPI's TestClient instead, so the UI and the API run together in one process.
"""
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import app

UI = Path(__file__).resolve().parents[1] / "ui"


@pytest.fixture()
def api(monkeypatch):
    with TestClient(app) as tc:
        def fake_request(method, url, headers=None, timeout=None, **kwargs):
            path = url.replace("http://testserver", "")
            return tc.request(method, path, headers=headers, **kwargs)

        monkeypatch.setattr(requests, "request", fake_request)
        monkeypatch.setenv("API_URL", "http://testserver")
        monkeypatch.setenv("API_USERNAME", "demo")
        monkeypatch.setenv("API_PASSWORD", "demo-password")
        yield tc


def signed_in(page: str) -> AppTest:
    at = AppTest.from_file(str(UI / page), default_timeout=60)
    at.run()
    if at.sidebar.button and any(b.label == "Sign in" for b in at.sidebar.button):
        next(b for b in at.sidebar.button if b.label == "Sign in").click().run()
    return at


def test_home_shows_model_card(api):
    at = signed_in("app.py")
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Test ROC-AUC" in labels


def test_predict_page_end_to_end(api):
    at = signed_in("pages/1_Predict.py")
    predict = next(b for b in at.button if b.label == "Predict")
    predict.click().run()
    assert not at.exception
    assert any(m.label == "Churn probability" for m in at.metric)


def test_predict_page_catches_bad_input_before_calling_api(api):
    at = signed_in("pages/1_Predict.py")
    at.selectbox[1].set_value("none")          # internet service
    at.number_input[1].set_value(120.0)        # monthly charges: breaks the cross-field rule
    next(b for b in at.button if b.label == "Predict").click().run()
    assert any("internet plan" in md.value for md in at.markdown)
