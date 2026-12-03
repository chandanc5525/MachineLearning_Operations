# Day 24: Authentication and project structure

Handbook: Chapter 24 · Repo chapters: `09_authentication_and_jwt.md`, `10_middleware_and_cors.md`, `12_routers_and_project_structure.md`

## Goal

Add users with hashed passwords, issue and check JWTs, scope every task to its owner, split the app into routers, and add request logging and CORS.

## Layout

```
taskflow/
├── main.py           wiring only: middleware, handlers, routers
├── config.py         Settings from env vars (pydantic-settings)
├── database.py
├── models.py         UserModel, TaskModel (owner_id foreign key)
├── schemas.py        UserCreate, UserOut, Token, Task*
├── security.py       bcrypt hashing, PyJWT tokens, get_current_user
├── crud.py           user and task queries, always filtered by owner
├── exceptions.py
├── middleware.py     request id + timing header + log line
└── routers/
    ├── auth.py       /auth/signup, /auth/login, /auth/me
    └── tasks.py      /tasks CRUD, all require a token
```

```bash
cd week05_fastapi/day24_auth_and_structure/taskflow
uvicorn main:app --reload
```

In `/docs`: sign up, press **Authorize**, log in, then create and list tasks.

## Try it yourself

1. Create two users. Prove that user A gets a 404 on user B's task.
2. Set `ACCESS_TOKEN_EXPIRE_MINUTES=1` in a `.env` file, wait a minute, and call `/auth/me`.
3. Paste a token into jwt.io. What can anyone read, and what can they not change? Why?
