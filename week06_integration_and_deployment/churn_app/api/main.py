"""Churn Prediction API.

Run locally from the churn_app folder:
    uvicorn api.main:app --reload
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.config import get_settings
from api.model_service import ChurnModel
from api.routers import auth, predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at start-up (before the first request) and once at shutdown."""
    s = get_settings()
    app.state.model = ChurnModel(s.model_path, s.meta_path, s.threshold)
    logging.getLogger("churn_api").info("model %s loaded", app.state.model.version)
    yield
    # nothing to clean up; close DB pools or HTTP clients here if you add them


settings = get_settings()
app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    problems = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "detail": problems})


@app.get("/health", tags=["meta"])
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    return {"status": "ok", "model_loaded": model is not None, "model_version": model.version if model else None}


app.include_router(auth.router)
app.include_router(predict.router)
