from datetime import datetime, timedelta, timezone

import jwt

from config import settings


def test_signup_returns_user_without_password(client):
    r = client.post("/auth/signup", json={"username": "ravi", "email": "ravi@example.com", "password": "longenough"})
    assert r.status_code == 201
    body = r.json()
    assert body["username"] == "ravi"
    assert "password" not in body and "hashed_password" not in body


def test_duplicate_username_is_rejected(client):
    payload = {"username": "ravi", "email": "ravi@example.com", "password": "longenough"}
    client.post("/auth/signup", json=payload)
    r = client.post("/auth/signup", json=payload | {"email": "other@example.com"})
    assert r.status_code == 409


def test_short_password_fails_validation(client):
    r = client.post("/auth/signup", json={"username": "ravi", "email": "ravi@example.com", "password": "short"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["field"] == "password"


def test_login_with_wrong_password(client):
    client.post("/auth/signup", json={"username": "ravi", "email": "ravi@example.com", "password": "longenough"})
    r = client.post("/auth/login", data={"username": "ravi", "password": "wrong-one"})
    assert r.status_code == 401


def test_me_requires_a_token(client):
    assert client.get("/auth/me").status_code == 401


def test_me_with_token(client, auth_headers):
    r = client.get("/auth/me", headers=auth_headers)
    assert r.status_code == 200 and r.json()["username"] == "asha"


def test_expired_token_is_rejected(client, auth_headers):
    expired = jwt.encode({"sub": "asha", "exp": datetime.now(timezone.utc) - timedelta(minutes=1)},
                         settings.secret_key, algorithm=settings.algorithm)
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
