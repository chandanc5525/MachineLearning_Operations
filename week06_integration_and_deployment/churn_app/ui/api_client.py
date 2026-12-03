"""A thin, typed client for the churn API.

Every response is parsed into the shared Pydantic models, so the pages work
with objects (pred.risk_band) instead of raw dictionaries (r.json()["risk_band"]).
"""
import os
import sys
from pathlib import Path

import requests

# Make the shared/ package importable when Streamlit runs ui/app.py (locally or on Streamlit Cloud)
sys.path.append(str(Path(__file__).resolve().parents[1]))

from shared.schemas import BatchPredictionOut, ChurnInput, ModelInfo, PredictionOut, Token  # noqa: E402


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None, details: list | None = None):
        super().__init__(message)
        self.status, self.details = status, details or []


def setting(name: str, default: str | None = None) -> str | None:
    """Read from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


class ChurnApiClient:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            r = requests.request(method, f"{self.base_url}{path}", headers=self._headers(),
                                 timeout=self.timeout, **kwargs)
        except requests.ConnectionError:
            raise ApiError(f"Cannot reach the API at {self.base_url}. Is it running?")
        except requests.Timeout:
            raise ApiError("The API took too long to answer. On a free host it may be waking up; try again.")
        if r.status_code >= 400:
            try:
                body = r.json()
            except ValueError:
                body = {"detail": r.text}
            detail = body.get("detail")
            details = detail if isinstance(detail, list) else []
            message = detail if isinstance(detail, str) else f"Request failed ({r.status_code})"
            raise ApiError(message, r.status_code, details)
        return r.json()

    # --- endpoints -------------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/health")

    def login(self, username: str, password: str) -> str:
        data = self._request("POST", "/auth/token", data={"username": username, "password": password})
        self.token = Token(**data).access_token
        return self.token

    def model_info(self) -> ModelInfo:
        return ModelInfo(**self._request("GET", "/model/info"))

    def predict(self, customer: ChurnInput) -> PredictionOut:
        data = self._request("POST", "/predict", json=customer.model_dump(mode="json"))
        return PredictionOut.model_validate(
            {k: data[k] for k in ("churn_probability", "threshold", "model_version")})

    def predict_batch(self, filename: str, content: bytes) -> BatchPredictionOut:
        data = self._request("POST", "/predict/batch", files={"file": (filename, content, "text/csv")})
        return BatchPredictionOut.model_validate(data)
