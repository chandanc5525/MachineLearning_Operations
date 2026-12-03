import pandas as pd
import plotly.express as px
import streamlit as st

from bootcamp.data import CHURN_CATEGORICAL, CHURN_NUMERIC
from model_utils import customer_form, load_model, predict_one, risk_band

st.title("Score one customer")
with st.form("predict"):
    customer = customer_form(key="predict")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    p = predict_one(customer)
    band = risk_band(p)
    c1, c2 = st.columns([1, 2])
    c1.metric("Churn probability", f"{p:.1%}")
    c1.metric("Risk band", band)
    (c1.error if band == "High" else c1.warning if band == "Medium" else c1.success)(
        {"High": "Call this customer this week.", "Medium": "Offer a contract upgrade.",
         "Low": "No action needed."}[band])

    # Explain this one prediction with SHAP values
    try:
        import shap

        pipe = load_model()
        pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
        Xt = pre.transform(pd.DataFrame([customer])[CHURN_NUMERIC + CHURN_CATEGORICAL])
        values = shap.TreeExplainer(model).shap_values(Xt)[0]
        contrib = (pd.Series(values, index=pre.get_feature_names_out())
                   .rename(lambda s: s.replace("num__", "").replace("cat__", ""))
                   .loc[lambda s: s.abs() > 0.01].sort_values())
        fig = px.bar(contrib, orientation="h", labels={"value": "push towards churn (log-odds)", "index": ""},
                     title="Why: what pushed this prediction up or down")
        fig.update_layout(showlegend=False, height=380)
        c2.plotly_chart(fig)
    except ImportError:
        c2.info("Install shap to see the explanation for each prediction.")
