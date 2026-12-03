"""Day 26 - pydantic-settings for configuration, TypeAdapter for plain types.

Settings read environment variables (and an optional .env file), check their
types, and fail at start-up if something required is missing. That is much
better than failing at 2 AM on the first request that needs the value.
"""
import os

from pydantic import BaseModel, Field, SecretStr, TypeAdapter, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHURN_", env_file=".env", extra="ignore")

    model_path: str = "models/churn_pipeline.joblib"
    threshold: float = Field(0.5, ge=0, le=1)
    secret_key: SecretStr  # required: no default, and hidden when printed
    cors_origins: list[str] = ["http://localhost:8501"]


os.environ["CHURN_SECRET_KEY"] = "demo-secret-from-env"
os.environ["CHURN_THRESHOLD"] = "0.35"
os.environ["CHURN_CORS_ORIGINS"] = '["https://my-app.streamlit.app"]'  # lists are given as JSON
s = Settings()
print(s)  # secret_key prints as '**********'
print("real secret:", s.secret_key.get_secret_value(), "| threshold type:", type(s.threshold).__name__)

os.environ["CHURN_THRESHOLD"] = "1.7"
try:
    Settings()
except ValidationError as e:
    print("bad config caught at start-up:", e.errors()[0]["loc"], e.errors()[0]["msg"])


# TypeAdapter: validate things that are not a BaseModel, e.g. a list of rows from a CSV
class Row(BaseModel):
    customer_id: str
    monthly_charges: float = Field(gt=0)


rows = TypeAdapter(list[Row]).validate_python([
    {"customer_id": "C1", "monthly_charges": "70.5"},
    {"customer_id": "C2", "monthly_charges": 39},
])
print("validated rows:", rows)
