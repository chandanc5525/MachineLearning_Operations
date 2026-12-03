"""Day 19 - Churn prediction app, model running inside Streamlit.

Run from the repo root:
    streamlit run week04_streamlit/day19_ml_app/Home.py
Needs models/churn_pipeline.joblib (Day 12).
"""
import streamlit as st

from model_utils import load_meta, load_model

st.set_page_config(page_title="Churn predictor", layout="wide")
st.title("Customer churn predictor")
meta = load_meta()
load_model()  # warm the cache so the first prediction is instant

c1, c2, c3 = st.columns(3)
c1.metric("Model", meta["model_name"], meta["version"])
c2.metric("Test ROC-AUC", meta["metrics"]["test_roc_auc"])
c3.metric("Trained on", meta["trained_on"])

st.markdown(
    """
Use the pages on the left:

- **Predict**: score one customer and see why the model thinks so
- **What if**: change one input and watch the risk move
- **Batch**: upload a CSV and score every row
"""
)
