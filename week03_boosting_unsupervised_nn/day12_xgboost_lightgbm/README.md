# Day 12: XGBoost, LightGBM and tuning

Handbook: Chapter 12

## Goal

Build one `Pipeline` that holds preprocessing and model together, tune it, deal with class imbalance, explain it, and save it for use in Streamlit (Week 4) and FastAPI (Week 6).

## Files

| File | What it shows |
| --- | --- |
| `01_train_churn_pipeline.py` | `ColumnTransformer` + `XGBClassifier` pipeline; `RandomizedSearchCV`; saves `models/churn_pipeline.joblib` and `models/churn_pipeline.json` |
| `02_compare_boosters.py` | HistGradientBoosting vs XGBoost vs LightGBM with early stopping |
| `03_evaluation.py` | Learning curve, permutation importance and SHAP summary for the saved model |

Run `01_train_churn_pipeline.py` before anything in Week 4 or Week 6. Both weeks load the saved model.

## Try it yourself

1. Remove `scale_pos_weight`. What happens to recall on churners at a 0.5 threshold?
2. Swap XGBoost for LightGBM inside the pipeline and rerun the search. Which wins, and by how much?
3. From the SHAP plot, write three sentences a retention manager could act on.
