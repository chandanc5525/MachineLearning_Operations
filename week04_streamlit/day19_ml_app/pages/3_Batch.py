import pandas as pd
import plotly.express as px
import streamlit as st

from bootcamp.data import CHURN_CATEGORICAL, CHURN_NUMERIC
from model_utils import load_model, risk_band

st.title("Score a CSV")
st.caption("The file needs these columns: " + ", ".join(CHURN_NUMERIC + CHURN_CATEGORICAL))
file = st.file_uploader("Customer CSV", type="csv")
if file is None:
    st.stop()

df = pd.read_csv(file)
missing = set(CHURN_NUMERIC + CHURN_CATEGORICAL) - set(df.columns)
if missing:
    st.error(f"Missing columns: {', '.join(sorted(missing))}")
    st.stop()

with st.spinner("Scoring..."):
    df["churn_probability"] = load_model().predict_proba(df[CHURN_NUMERIC + CHURN_CATEGORICAL])[:, 1].round(4)
    df["risk_band"] = df.churn_probability.map(risk_band)

c1, c2, c3 = st.columns(3)
c1.metric("Customers", len(df))
c2.metric("High risk", int((df.risk_band == "High").sum()))
c3.metric("Average risk", f"{df.churn_probability.mean():.1%}")
st.plotly_chart(px.histogram(df, x="churn_probability", nbins=30, title="Distribution of churn risk"))
st.dataframe(df.sort_values("churn_probability", ascending=False))
st.download_button("Download scored CSV", df.to_csv(index=False), "scored_customers.csv", "text/csv")
