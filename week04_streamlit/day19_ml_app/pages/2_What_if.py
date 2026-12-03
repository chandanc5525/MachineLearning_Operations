import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from model_utils import customer_form, predict_one

st.title("What if?")
st.caption("Set up a customer, then see how the risk changes as one input moves.")
customer = customer_form(key="whatif")
st.metric("Current churn probability", f"{predict_one(customer):.1%}")

feature = st.selectbox("Vary this input", ["tenure_months", "monthly_charges", "support_calls", "contract"])
if feature == "contract":
    values = ["month-to-month", "one-year", "two-year"]
elif feature == "tenure_months":
    values = list(range(0, 73, 3))
elif feature == "monthly_charges":
    values = list(np.arange(20, 121, 5).astype(float))
else:
    values = list(range(0, 11))

rows = [{"value": v, "churn probability": predict_one(customer | {feature: v})} for v in values]
curve = pd.DataFrame(rows)
chart = px.bar if feature == "contract" else px.line
fig = chart(curve, x="value", y="churn probability", title=f"Churn risk as {feature} changes", range_y=[0, 1])
st.plotly_chart(fig)
