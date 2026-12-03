"""Settings read from environment variables (or a .env file), never hard-coded."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    secret_key: str = "dev-only-change-me-in-production-32b"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    database_url: str = "sqlite:///./taskflow.db"
    cors_origins: list[str] = ["http://localhost:8501", "http://localhost:3000"]


settings = Settings()
