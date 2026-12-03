# Day 25: Async, background tasks and testing, plus checkpoint 5

Handbook: Chapter 25 · Repo chapters: `11_background_tasks_and_async.md`, `13_testing_fastapi.md`

## Goal

Know when to write `async def` and when to write `def`, send slow side work to a background task, and cover the API with fast, isolated tests.

## What changed since Day 24

| File | Change |
| --- | --- |
| `notifications.py` | New: a slow "send email" stand-in |
| `routers/tasks.py` | `POST /tasks` queues a notification with `BackgroundTasks` |
| `routers/demo.py` | New: `def` vs `async def` vs blocking-inside-async, plus `asyncio.gather` |
| `tests/conftest.py` | In-memory SQLite with `StaticPool`, `dependency_overrides`, notification stub |
| `tests/test_auth.py`, `tests/test_tasks.py` | 16 tests: signup, login, expired token, CRUD, filters, ownership, headers |

```bash
cd week05_fastapi/day25_async_and_testing/taskflow
pytest
uvicorn main:app --reload
```

## Checkpoint 5 (75 minutes)

Add a `projects` resource: a project has a name and an owner, and a task can belong to a project. You need:

1. Model, schemas, CRUD and a router with auth
2. `GET /projects/{id}/tasks` returning only the caller's tasks
3. At least 5 new passing tests, including one for ownership
