import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import ApiError
from session import client, require_login, show_api_error

st.title("Score a CSV")
require_login()
st.caption("One customer per row. Columns: tenure_months, monthly_charges, support_calls, senior_citizen, "
           "contract, internet_service, payment_method, paperless_billing (customer_id optional).")

file = st.file_uploader("Customer CSV", type="csv")
if file is None:
    st.stop()

try:
    with st.spinner("Scoring on the API..."):
        result = client().predict_batch(file.name, file.getvalue())
except ApiError as e:
    show_api_error(e)
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Rows received", result.rows_received)
c2.metric("Rows scored", result.rows_scored)
c3.metric("Rows with errors", len(result.errors))

if result.predictions:
    df = pd.DataFrame([p.model_dump() for p in result.predictions])
    st.plotly_chart(px.histogram(df, x="churn_probability", color="risk_band", nbins=30,
                                 title="Distribution of churn risk"))
    st.dataframe(df.sort_values("churn_probability", ascending=False), hide_index=True)
    st.download_button("Download results", df.to_csv(index=False), "churn_scores.csv", "text/csv")

if result.errors:
    st.subheader("Rows that could not be scored")
    st.dataframe(pd.DataFrame([{"row": e.row, "problems": "; ".join(e.errors)} for e in result.errors]),
                 hide_index=True)
