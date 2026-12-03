from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (or a local .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Churn Prediction API"
    model_path: str = "models/churn_pipeline.joblib"
    meta_path: str = "models/churn_pipeline.json"
    threshold: float | None = Field(None, ge=0, le=1, description="Overrides the threshold in the metadata")

    require_auth: bool = True
    api_username: str = "demo"
    api_password: SecretStr = SecretStr("demo-password")
    secret_key: SecretStr = SecretStr("dev-only-change-me-before-deploying-32b")
    token_minutes: int = 60

    cors_origins: list[str] = ["http://localhost:8501"]
    max_batch_rows: int = 5000


@lru_cache
def get_settings() -> Settings:
    return Settings()
