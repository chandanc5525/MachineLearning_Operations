import streamlit as st
from pydantic import ValidationError

from api_client import ApiError
from session import client, require_login, show_api_error
from shared.schemas import ChurnInput

st.title("Score one customer")
require_login()

with st.form("customer"):
    c1, c2 = st.columns(2)
    with c1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=5)
        charges = st.number_input("Monthly charges", min_value=0.0, max_value=500.0, value=89.5, step=0.5)
        calls = st.number_input("Support calls (last 6 months)", min_value=0, max_value=50, value=3)
        senior = st.checkbox("Senior citizen")
    with c2:
        contract = st.selectbox("Contract", ["month-to-month", "one-year", "two-year"])
        internet = st.selectbox("Internet service", ["fiber", "dsl", "none"])
        payment = st.selectbox("Payment method", ["electronic-check", "credit-card", "bank-transfer", "mailed-check"])
        paperless = st.radio("Paperless billing", ["yes", "no"], horizontal=True)
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    # 1. Validate on the client with the shared schema: no wasted API call for bad input
    try:
        customer = ChurnInput(tenure_months=tenure, monthly_charges=charges, support_calls=calls,
                              senior_citizen=senior, contract=contract, internet_service=internet,
                              payment_method=payment, paperless_billing=paperless)
    except ValidationError as e:
        st.error("Please fix the form:")
        for err in e.errors():
            st.write(f"- **{'.'.join(map(str, err['loc'])) or 'form'}**: {err['msg']}")
        st.stop()

    # 2. Call the API; the response comes back as a PredictionOut object
    try:
        with st.spinner("Asking the model..."):
            pred = client().predict(customer)
    except ApiError as e:
        show_api_error(e)
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Churn probability", f"{pred.churn_probability:.1%}")
    c2.metric("Risk band", pred.risk_band.title())
    c3.metric("Will churn?", "Yes" if pred.will_churn else "No", help=f"threshold {pred.threshold}")
    st.progress(pred.churn_probability)
    action = {"high": "Call this customer this week and offer a longer contract.",
              "medium": "Send a retention offer with the next bill.",
              "low": "No action needed."}[pred.risk_band]
    (st.error if pred.risk_band == "high" else st.warning if pred.risk_band == "medium" else st.success)(action)
    with st.expander("Request and response"):
        st.json({"request": customer.model_dump(mode="json"), "response": pred.model_dump()})
