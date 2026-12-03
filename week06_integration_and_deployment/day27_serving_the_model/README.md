# Day 27: Serving the model with FastAPI

Handbook: Chapter 27 · Code: `../churn_app/api/` and `../churn_app/tests/test_api.py`

## Goal

Turn a saved scikit-learn pipeline into a reliable HTTP service. Load the model once, validate every input, version the responses, score CSV files, protect the endpoints, and test it all.

## Walkthrough order

1. `api/config.py`: every setting from the environment, with types
2. `api/model_service.py`: `ChurnModel` loads the pipeline and metadata and warns on library version drift
3. `api/main.py`: the `lifespan` function loads the model at start-up into `app.state.model`; one error format
4. `api/routers/predict.py`: `/predict` (plain `def`, because it is CPU work), `/predict/batch` (row-by-row validation, partial success), `/model/info`
5. `api/security.py`, `api/routers/auth.py`: a service account and JWT
6. `tests/test_api.py`: 9 tests, including "a two-year contract must lower risk" as a model sanity check

```bash
cd week06_integration_and_deployment/churn_app
pytest tests/test_api.py
uvicorn api.main:app --reload
```

## Lab

Serve your checkpoint 3 model as well: add `/v2/predict` with its own input schema, or run a second copy of the service with different `MODEL_PATH` and `META_PATH` env vars.
