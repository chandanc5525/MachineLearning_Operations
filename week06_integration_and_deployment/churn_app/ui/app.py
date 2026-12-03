"""Churn Predictor UI (Streamlit). All predictions come from the FastAPI service.

Run locally from the churn_app folder (with the API already running):
    streamlit run ui/app.py
"""
import streamlit as st

from api_client import ApiError
from session import client, sidebar_login

st.set_page_config(page_title="Churn Predictor", layout="wide")
st.title("Customer churn predictor")

try:
    health = client().health()
    st.caption(f"API status: {health['status']} | model {health['model_version']}")
except ApiError as e:
    st.error(str(e))
    st.stop()

if not sidebar_login():
    st.info("Sign in from the sidebar to start.")
    st.stop()

try:
    info = client().model_info()
except ApiError as e:
    st.error(str(e))
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", info.model_name, info.version)
c2.metric("Test ROC-AUC", info.metrics.get("test_roc_auc"))
c3.metric("Decision threshold", info.threshold)
c4.metric("Trained on", info.trained_on)

st.markdown(
    """
**Pages**

- **Predict**: score one customer. The form is checked with the shared `ChurnInput` schema before anything is sent.
- **Batch**: upload a CSV; the API validates every row and reports the ones it could not score.
- **What if**: see how the risk moves when one input changes.
"""
)
