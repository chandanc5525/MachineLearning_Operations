from conftest import signup_and_login


def test_create_and_get_task(client, auth_headers):
    r = client.post("/tasks", json={"title": "Write unit tests", "priority": "high"}, headers=auth_headers)
    assert r.status_code == 201
    task_id = r.json()["id"]
    r = client.get(f"/tasks/{task_id}", headers=auth_headers)
    assert r.status_code == 200
    assert r.json()["title"] == "Write unit tests" and r.json()["done"] is False


def test_creating_a_task_sends_a_notification(client, auth_headers):
    client.post("/tasks", json={"title": "Notify me"}, headers=auth_headers)
    assert client.sent_notifications == [("asha", "Notify me")]


def test_invalid_priority(client, auth_headers):
    r = client.post("/tasks", json={"title": "Bad priority", "priority": "urgent"}, headers=auth_headers)
    assert r.status_code == 422


def test_tasks_require_auth(client):
    assert client.get("/tasks").status_code == 401


def test_list_filter_and_pagination(client, auth_headers):
    for i in range(5):
        client.post("/tasks", json={"title": f"Task number {i}"}, headers=auth_headers)
    client.patch("/tasks/1", json={"done": True}, headers=auth_headers)
    assert len(client.get("/tasks", params={"done": True}, headers=auth_headers).json()) == 1
    assert len(client.get("/tasks", params={"limit": 2}, headers=auth_headers).json()) == 2
    assert client.get("/tasks", params={"limit": 0}, headers=auth_headers).status_code == 422


def test_patch_only_changes_sent_fields(client, auth_headers):
    client.post("/tasks", json={"title": "Original title", "priority": "low"}, headers=auth_headers)
    r = client.patch("/tasks/1", json={"done": True}, headers=auth_headers)
    assert r.json()["title"] == "Original title" and r.json()["priority"] == "low" and r.json()["done"] is True


def test_delete_then_404(client, auth_headers):
    client.post("/tasks", json={"title": "Temporary"}, headers=auth_headers)
    assert client.delete("/tasks/1", headers=auth_headers).status_code == 204
    assert client.get("/tasks/1", headers=auth_headers).status_code == 404


def test_users_cannot_see_each_others_tasks(client, auth_headers):
    client.post("/tasks", json={"title": "Asha private task"}, headers=auth_headers)
    other = signup_and_login(client, "vikram", "another-pass")
    assert client.get("/tasks/1", headers=other).status_code == 404
    assert client.get("/tasks", headers=other).json() == []
    assert client.delete("/tasks/1", headers=other).status_code == 404


def test_middleware_adds_headers(client):
    r = client.get("/health")
    assert "X-Request-ID" in r.headers and "X-Process-Time-ms" in r.headers
