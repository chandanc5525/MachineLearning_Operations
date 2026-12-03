"""Day 23 - Dependencies, SQLAlchemy, CRUD and global error handling.

Run:  uvicorn main:app --reload      (from the taskflow folder)
"""
from fastapi import Depends, FastAPI, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

import crud
from database import Base, engine, get_db
from exceptions import TaskNotFoundError
from schemas import TaskCreate, TaskOut, TaskUpdate

Base.metadata.create_all(bind=engine)
app = FastAPI(title="TaskFlow API", version="0.3.0")


# --- Dependencies ------------------------------------------------------------
class Pagination:
    """A reusable dependency: any endpoint that needs paging just declares it."""

    def __init__(self, skip: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=100)):
        self.skip, self.limit = skip, limit


# --- Error handlers ----------------------------------------------------------
@app.exception_handler(TaskNotFoundError)
def task_not_found(request: Request, exc: TaskNotFoundError):
    return JSONResponse(status_code=404, content={"error": "not_found", "detail": f"Task {exc.task_id} not found"})


@app.exception_handler(RequestValidationError)
def validation_error(request: Request, exc: RequestValidationError):
    """One consistent error shape for the whole API."""
    problems = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "detail": problems})


# --- Endpoints -----------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tasks", response_model=TaskOut, status_code=status.HTTP_201_CREATED)
def create_task(data: TaskCreate, db: Session = Depends(get_db)):
    return crud.create_task(db, data)


@app.get("/tasks", response_model=list[TaskOut])
def list_tasks(done: bool | None = None, page: Pagination = Depends(), db: Session = Depends(get_db)):
    return crud.list_tasks(db, done, page.skip, page.limit)


@app.get("/tasks/{task_id}", response_model=TaskOut)
def get_task(task_id: int, db: Session = Depends(get_db)):
    return crud.get_task(db, task_id)


@app.patch("/tasks/{task_id}", response_model=TaskOut)
def update_task(task_id: int, data: TaskUpdate, db: Session = Depends(get_db)):
    return crud.update_task(db, task_id, data)


@app.delete("/tasks/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_task(task_id: int, db: Session = Depends(get_db)):
    crud.delete_task(db, task_id)
