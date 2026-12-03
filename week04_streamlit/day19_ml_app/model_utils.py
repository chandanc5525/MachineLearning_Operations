"""Shared helpers for the Day 19 churn app pages.

The model is loaded once per server process with st.cache_resource, not
once per rerun. That matters: loading a model on every click is the most
common reason a Streamlit ML app feels slow.
"""
import json

import joblib
import pandas as pd
import streamlit as st

from bootcamp.data import CHURN_CATEGORICAL, CHURN_NUMERIC, ROOT

MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"
META_PATH = ROOT / "models" / "churn_pipeline.json"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model not found. Run week03_.../day12_xgboost_lightgbm/01_train_churn_pipeline.py first.")
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta() -> dict:
    return json.loads(META_PATH.read_text())


def customer_form(defaults: dict | None = None, key: str = "form") -> dict:
    """Draw the input widgets and return one customer as a dict."""
    meta = load_meta()
    d = {"tenure_months": 12, "monthly_charges": 70.0, "support_calls": 1, "senior_citizen": 0,
         "contract": "month-to-month", "internet_service": "fiber",
         "payment_method": "electronic-check", "paperless_billing": "yes"} | (defaults or {})
    c1, c2 = st.columns(2)
    with c1:
        tenure = st.slider("Tenure (months)", 0, 72, d["tenure_months"], key=f"{key}_tenure")
        charges = st.slider("Monthly charges", 18.0, 120.0, float(d["monthly_charges"]), step=0.5, key=f"{key}_charges")
        calls = st.number_input("Support calls (last 6 months)", 0, 20, d["support_calls"], key=f"{key}_calls")
        senior = st.toggle("Senior citizen", bool(d["senior_citizen"]), key=f"{key}_senior")
    with c2:
        cats = meta["categories"]
        contract = st.selectbox("Contract", cats["contract"], cats["contract"].index(d["contract"]), key=f"{key}_contract")
        internet = st.selectbox("Internet service", cats["internet_service"],
                                cats["internet_service"].index(d["internet_service"]), key=f"{key}_internet")
        payment = st.selectbox("Payment method", cats["payment_method"],
                               cats["payment_method"].index(d["payment_method"]), key=f"{key}_payment")
        paperless = st.radio("Paperless billing", cats["paperless_billing"],
                             cats["paperless_billing"].index(d["paperless_billing"]), horizontal=True,
                             key=f"{key}_paperless")
    return {"tenure_months": tenure, "monthly_charges": charges, "support_calls": int(calls),
            "senior_citizen": int(senior), "contract": contract, "internet_service": internet,
            "payment_method": payment, "paperless_billing": paperless}


def predict_one(customer: dict) -> float:
    X = pd.DataFrame([customer])[CHURN_NUMERIC + CHURN_CATEGORICAL]
    return float(load_model().predict_proba(X)[0, 1])


def risk_band(p: float) -> str:
    return "High" if p >= 0.6 else "Medium" if p >= 0.35 else "Low"
