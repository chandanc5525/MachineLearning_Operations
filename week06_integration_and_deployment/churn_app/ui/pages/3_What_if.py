import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import ApiError
from session import client, require_login, show_api_error
from shared.schemas import ChurnInput

st.title("What if?")
require_login()

base = ChurnInput(tenure_months=st.sidebar.slider("Tenure", 0, 72, 6),
                  monthly_charges=st.sidebar.slider("Monthly charges", 20.0, 120.0, 85.0),
                  support_calls=st.sidebar.slider("Support calls", 0, 10, 2),
                  contract=st.sidebar.selectbox("Contract", ["month-to-month", "one-year", "two-year"]),
                  internet_service="fiber", payment_method="electronic-check")

feature = st.selectbox("Vary", ["contract", "tenure_months", "support_calls"])
values = {"contract": ["month-to-month", "one-year", "two-year"],
          "tenure_months": list(range(0, 73, 6)),
          "support_calls": list(range(0, 9))}[feature]

try:
    with st.spinner(f"Calling the API {len(values)} times..."):
        rows = [{"value": v, "churn probability": client().predict(base.model_copy(update={feature: v})).churn_probability}
                for v in values]
except ApiError as e:
    show_api_error(e)
    st.stop()

df = pd.DataFrame(rows)
chart = px.bar if feature == "contract" else px.line
st.plotly_chart(chart(df, x="value", y="churn probability", range_y=[0, 1], title=f"Churn risk vs {feature}"))
st.caption("Tip: for many what-if points, add a /predict/many endpoint that takes a list in one call.")
