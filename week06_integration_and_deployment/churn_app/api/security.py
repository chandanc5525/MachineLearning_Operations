"""A single service account with a JWT, enough to keep a public API private.

For many users, swap this for the TaskFlow user table from Week 5.
"""
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from api.config import Settings, get_settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)
ALGORITHM = "HS256"


def check_credentials(username: str, password: str, settings: Settings) -> bool:
    # compare_digest takes the same time whether the first or last character is wrong
    ok_user = secrets.compare_digest(username, settings.api_username)
    ok_pass = secrets.compare_digest(password, settings.api_password.get_secret_value())
    return ok_user and ok_pass


def create_token(username: str, settings: Settings) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.token_minutes)
    return jwt.encode({"sub": username, "exp": exp}, settings.secret_key.get_secret_value(), algorithm=ALGORITHM)


def require_user(token: str | None = Depends(oauth2_scheme), settings: Settings = Depends(get_settings)) -> str:
    if not settings.require_auth:
        return "anonymous"
    error = HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated", headers={"WWW-Authenticate": "Bearer"})
    if not token:
        raise error
    try:
        payload = jwt.decode(token, settings.secret_key.get_secret_value(), algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        raise error
    return payload["sub"]
