"""Day 17 - An EDA app: upload any CSV and explore it.

Run:  streamlit run week04_streamlit/day17_data_apps/eda_app.py
If no file is uploaded, the churn dataset from Day 12 is used.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from bootcamp.data import load_churn

st.set_page_config(page_title="EDA app", layout="wide")
st.title("Quick EDA")


@st.cache_data  # runs once per distinct input, then serves the cached result
def read_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


@st.cache_data
def default_data() -> pd.DataFrame:
    return load_churn()


uploaded = st.sidebar.file_uploader("Upload a CSV", type="csv")
df = read_csv(uploaded) if uploaded else default_data()
st.sidebar.caption("Using: " + (uploaded.name if uploaded else "churn.csv (built-in)"))

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("Missing cells", int(df.isna().sum().sum()))

tab_data, tab_summary, tab_charts = st.tabs(["Data", "Summary", "Charts"])
with tab_data:
    st.dataframe(df, height=350)
with tab_summary:
    st.subheader("Numeric columns")
    st.dataframe(df.describe().T.round(2))
    st.subheader("Missing values")
    st.dataframe(df.isna().sum().rename("missing").to_frame())
with tab_charts:
    numeric = df.select_dtypes("number").columns.tolist()
    categorical = df.select_dtypes(exclude="number").columns.tolist()
    left, right = st.columns(2)
    with left:
        col = st.selectbox("Histogram of", numeric)
        colour = st.selectbox("Colour by", [None] + categorical + [c for c in numeric if df[c].nunique() <= 5])
        st.plotly_chart(px.histogram(df, x=col, color=colour, barmode="overlay", opacity=0.7))
    with right:
        x = st.selectbox("Scatter x", numeric, index=0)
        y = st.selectbox("Scatter y", numeric, index=min(1, len(numeric) - 1))
        st.plotly_chart(px.scatter(df.sample(min(len(df), 2000), random_state=0), x=x, y=y, color=colour,
                                   opacity=0.6))
    if len(numeric) > 1:
        st.subheader("Correlation")
        st.plotly_chart(px.imshow(df[numeric].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                                  zmin=-1, zmax=1))
