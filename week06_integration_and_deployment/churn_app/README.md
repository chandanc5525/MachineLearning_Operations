# Churn Predictor: FastAPI + Streamlit + Pydantic

The Week 6 project. A scikit-learn/XGBoost churn model sits behind a FastAPI service, and a Streamlit app calls that service. Both sides share one set of Pydantic schemas.

```
Streamlit form ─► ChurnInput (checked in the UI) ─► POST /predict ─► ChurnInput (checked again in the API)
                                                                       │
Streamlit page ◄── PredictionOut (parsed back) ◄── JSON ◄── model.predict_proba
```

## Layout

```
churn_app/
├── shared/schemas.py      ChurnInput, PredictionOut, BatchPredictionOut, ModelInfo, Token
├── api/
│   ├── main.py            app, lifespan (loads the model once), error format, /health
│   ├── config.py          Settings from env vars (pydantic-settings)
│   ├── model_service.py   ChurnModel: load, version check, predict_proba
│   ├── security.py        service-account login, JWT, require_user
│   ├── routers/auth.py    POST /auth/token
│   ├── routers/predict.py GET /model/info, POST /predict, POST /predict/batch
│   └── requirements.txt
├── ui/
│   ├── app.py             home: API status, sign-in, model card
│   ├── api_client.py      typed client: every response parsed into shared schemas
│   ├── session.py         one client per browser session, sign-in gate
│   ├── pages/             1_Predict, 2_Batch, 3_What_if
│   └── requirements.txt
├── models/                churn_pipeline.joblib + .json (from Day 12)
├── tests/                 test_schemas.py, test_api.py, test_ui.py (25 tests)
├── .streamlit/            config.toml, secrets.toml.example
├── Dockerfile.api, Dockerfile.ui, docker-compose.yml, render.yaml
├── sample_batch.csv       25 customers, 2 deliberately bad rows
└── .env.example
```

## Run locally

```bash
cd week06_integration_and_deployment/churn_app
pip install -r requirements-dev.txt
cp .env.example .env

pytest                                  # 25 tests: schemas, API, UI against API
uvicorn api.main:app --reload           # terminal 1 -> http://localhost:8000/docs
streamlit run ui/app.py                 # terminal 2 -> http://localhost:8501
```

Default sign-in: `demo` / `demo-password` (set in `.env`).

Or run both in containers: `docker compose up --build`.

## Deploy (Day 29)

Put the contents of `churn_app/` in its own GitHub repository first, with the `models/` folder committed.

### 1. API on Render

1. In Render, choose **New > Blueprint** and select the repo. Render reads `render.yaml`.
2. Enter values for `API_USERNAME` and `API_PASSWORD` when asked. `SECRET_KEY` is generated for you.
3. Wait for the build, then open `https://<your-service>.onrender.com/health`. It should show `"model_loaded": true`.
4. Note: on the free plan the service sleeps when idle, and the first request after that takes a while. The UI client shows a clear "waking up" message when this happens.

### 2. UI on Streamlit Community Cloud

1. On share.streamlit.io, create an app from the same repo with main file path `ui/app.py`. Streamlit Cloud installs `ui/requirements.txt` because it sits next to the entry point.
2. In **Advanced settings**, pick Python 3.12 and paste the secrets:
   ```toml
   API_URL = "https://<your-service>.onrender.com"
   API_USERNAME = "..."
   API_PASSWORD = "..."
   ```
3. Back in Render, set `CORS_ORIGINS` to `["https://<your-app>.streamlit.app"]`. Streamlit calls the API from its server, so CORS only matters if you later add a browser front end. Keeping the list tight is still good practice.

### 3. Smoke test the live URLs

- `GET /health` returns `model_loaded: true`
- `/docs`, then Authorize, then `POST /predict` with the example body returns a probability
- On the UI, sign in, score one customer, and upload `sample_batch.csv` (23 rows scored, 2 errors)

## Pitfalls we hit every batch

| Symptom | Cause | Fix |
| --- | --- | --- |
| `InconsistentVersionWarning` or crash on load | Server's scikit-learn differs from the one used in training | Pin the versions listed in `models/churn_pipeline.json` |
| `libgomp.so.1: cannot open shared object file` | XGBoost on a slim image | `apt-get install libgomp1` (already in `Dockerfile.api`) |
| UI says "Cannot reach the API" | Wrong `API_URL` secret, or trailing path | Use the bare base URL, no `/docs` |
| Works locally, 401 in the cloud | Different credentials in Render and Streamlit secrets | Make them match |
| First request very slow | Free-tier service waking from sleep | Expected; hit `/health` before the demo |
