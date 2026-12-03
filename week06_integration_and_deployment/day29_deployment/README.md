# Day 29: Deployment

Handbook: Chapter 29 · Code: `../churn_app/Dockerfile.api`, `Dockerfile.ui`, `docker-compose.yml`, `render.yaml`, `README.md`

## Goal

Ship both apps to the internet. The API runs on Render from a Docker image, and the UI runs on Streamlit Community Cloud. All configuration comes from environment variables and secrets, and the live URLs are smoke-tested.

## Steps

1. Run `python scripts/export_model.py ../../models` to copy the model in and print the library versions to pin
2. Run `pytest`, which must be green before anything is deployed
3. Run `docker compose up --build`, so the same images that will run in the cloud are tested locally first
4. Push `churn_app/` to a new GitHub repo, with `models/` committed and `.env` not committed
5. Create the Render Blueprint and set `API_USERNAME` and `API_PASSWORD`
6. Create the Streamlit Cloud app with main file `ui/app.py`, Python 3.12, and the secrets
7. Set `CORS_ORIGINS` on Render to the Streamlit URL
8. Run the smoke test from the project README

The full step-by-step instructions and a pitfalls table are in `../churn_app/README.md`.

After lunch: capstone build time. Your own model goes through the same flow.
