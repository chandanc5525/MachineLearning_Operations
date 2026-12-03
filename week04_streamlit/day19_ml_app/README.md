# Day 19: ML apps in Streamlit

Handbook: Chapter 19

## Goal

Put the Day 12 churn pipeline in front of users: single predictions with an explanation, what-if analysis, and batch scoring from a CSV.

## Files

| File | What it shows |
| --- | --- |
| `model_utils.py` | `st.cache_resource` model loading; one reusable customer form; risk bands |
| `Home.py` | Model card: name, version, test ROC-AUC, training date |
| `pages/1_Predict.py` | Form, probability, recommended action, per-prediction SHAP bar chart |
| `pages/2_What_if.py` | Vary one input and plot the churn probability |
| `pages/3_Batch.py` | CSV upload, column check, scoring, histogram and download |

```bash
python week03_boosting_unsupervised_nn/day12_xgboost_lightgbm/01_train_churn_pipeline.py   # once
streamlit run week04_streamlit/day19_ml_app/Home.py
```

To test the batch page, upload `data/churn.csv`.

## Try it yourself

1. Add a "Model report" page showing the Day 12 permutation-importance chart and the test metrics.
2. Let the user change the risk-band cut-offs from the sidebar.
3. In the batch page, what happens with a CSV where `contract` has a value the model never saw? Handle it gracefully.
