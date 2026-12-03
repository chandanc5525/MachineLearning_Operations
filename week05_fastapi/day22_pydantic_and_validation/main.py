"""Day 22 - Request bodies, response models, status codes and validation.

Run:  uvicorn main:app --reload      (from this folder)
"""
from enum import Enum

from fastapi import FastAPI, HTTPException, Path, Query, status
from pydantic import BaseModel, Field


class Priority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class TaskCreate(BaseModel):
    """What the client sends."""
    title: str = Field(..., min_length=3, max_length=100, examples=["Prepare Day 22 slides"])
    priority: Priority = Priority.medium
    estimate_hours: float = Field(1.0, gt=0, le=40, description="Rough effort in hours")
    tags: list[str] = Field(default_factory=list, max_length=5)


class TaskUpdate(BaseModel):
    """All fields optional: only send what changes."""
    title: str | None = Field(None, min_length=3, max_length=100)
    priority: Priority | None = None
    done: bool | None = None


class TaskOut(BaseModel):
    """What the API sends back. Internal fields never leak out."""
    id: int
    title: str
    priority: Priority
    estimate_hours: float
    tags: list[str]
    done: bool


app = FastAPI(title="TaskFlow API", version="0.2.0")
_db: dict[int, dict] = {}
_next_id = 1


@app.post("/tasks", response_model=TaskOut, status_code=status.HTTP_201_CREATED)
def create_task(task: TaskCreate):
    global _next_id
    record = {"id": _next_id, **task.model_dump(), "done": False, "internal_note": "never returned"}
    _db[_next_id] = record
    _next_id += 1
    return record  # response_model filters out internal_note


@app.get("/tasks", response_model=list[TaskOut])
def list_tasks(
    priority: Priority | None = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    search: str | None = Query(None, min_length=2, max_length=50),
):
    items = list(_db.values())
    if priority:
        items = [t for t in items if t["priority"] == priority]
    if search:
        items = [t for t in items if search.lower() in t["title"].lower()]
    return items[skip: skip + limit]


@app.get("/tasks/{task_id}", response_model=TaskOut)
def get_task(task_id: int = Path(..., ge=1)):
    if task_id not in _db:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Task {task_id} not found")
    return _db[task_id]


@app.patch("/tasks/{task_id}", response_model=TaskOut)
def update_task(update: TaskUpdate, task_id: int = Path(..., ge=1)):
    if task_id not in _db:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Task {task_id} not found")
    _db[task_id].update(update.model_dump(exclude_unset=True))  # only fields the client sent
    return _db[task_id]


@app.delete("/tasks/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_task(task_id: int = Path(..., ge=1)):
    if _db.pop(task_id, None) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Task {task_id} not found")
