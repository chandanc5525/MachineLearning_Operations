# Day 28: Connecting Streamlit to FastAPI

Handbook: Chapter 28 · Code: `../churn_app/ui/` and `../churn_app/tests/test_ui.py`

## Goal

Move the Day 19 app from "model inside Streamlit" to "Streamlit calls the API", using the shared Pydantic schemas on both sides.

## What changes compared with Day 19

| Day 19 (model in the UI) | Day 28 (UI calls the API) |
| --- | --- |
| `joblib.load` inside Streamlit | No model, no scikit-learn in the UI at all |
| Form values passed straight to the model | Form becomes a `ChurnInput`, validated before sending |
| Probability is a float | Response is a `PredictionOut` object with `risk_band` and `will_churn` |
| One process | Two services, configured by `API_URL` |
| No login | Sign in once; JWT kept in `st.session_state` |

## Walkthrough order

1. `ui/api_client.py`: `ChurnApiClient`, error handling (`ApiError`), responses parsed into schemas
2. `ui/session.py`: one client per browser session; the sidebar sign-in gate
3. `ui/pages/1_Predict.py`: client-side validation, then the API call, then the result
4. `ui/pages/2_Batch.py`: upload, server-side validation, partial results and an error table
5. `tests/test_ui.py`: AppTest pages running against the real API in one process

```bash
uvicorn api.main:app --reload       # terminal 1
streamlit run ui/app.py             # terminal 2
docker compose up --build           # or both at once
```

## Lab

Add `POST /predict/many` (a list of `ChurnInput` in one call) and switch the What-if page to it. Measure the difference.
