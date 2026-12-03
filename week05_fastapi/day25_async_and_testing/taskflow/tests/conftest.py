"""Test setup: a fresh in-memory database for every test, and no real notifications."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the taskflow folder

import main  # noqa: E402
from database import Base, get_db  # noqa: E402
import routers.tasks  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    # StaticPool keeps one connection, so the in-memory DB survives across requests
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    sent = []
    monkeypatch.setattr(routers.tasks, "notify_task_created", lambda user, title: sent.append((user, title)))
    main.app.dependency_overrides[get_db] = override_get_db
    with TestClient(main.app) as c:
        c.sent_notifications = sent
        yield c
    main.app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def signup_and_login(client, username="asha", password="s3cret-pass"):
    client.post("/auth/signup", json={"username": username, "email": f"{username}@example.com", "password": password})
    token = client.post("/auth/login", data={"username": username, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def auth_headers(client):
    return signup_and_login(client)
