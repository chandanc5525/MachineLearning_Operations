# Day 23: Dependencies, database and errors

Handbook: Chapter 23 · Repo chapters: `06_dependency_injection.md`, `07_database_integration_sqlalchemy.md`, `08_error_handling_and_exceptions.md`

## Goal

Store tasks in SQLite with SQLAlchemy, keep database code in `crud.py`, inject the session and pagination with `Depends`, and return one consistent error format.

## Layout

```
taskflow/
├── main.py        endpoints, dependencies, exception handlers
├── database.py    engine, SessionLocal, Base, get_db()
├── models.py      SQLAlchemy table: TaskModel
├── schemas.py     Pydantic: TaskCreate, TaskUpdate, TaskOut
├── crud.py        create / get / list / update / delete
└── exceptions.py  TaskNotFoundError
```

```bash
cd week05_fastapi/day23_database_and_errors/taskflow
uvicorn main:app --reload
```

`DATABASE_URL` can be set as an environment variable. The default is a local `taskflow.db` file.

## Try it yourself

1. Open `taskflow.db` with a SQLite viewer after creating a few tasks.
2. Add `GET /tasks/stats` returning counts by priority using a SQL `GROUP BY`.
3. Why is `get_db` a generator with `yield`, and what would break without the `finally`?
