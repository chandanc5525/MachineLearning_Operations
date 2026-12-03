"""Day 21 - First FastAPI app, path and query parameters.

Run:  uvicorn main:app --reload      (from this folder)
Docs: http://127.0.0.1:8000/docs
"""
from fastapi import FastAPI, HTTPException

app = FastAPI(title="TaskFlow API", version="0.1.0", description="Day 21: routing basics")

# In-memory "database" for today. Day 23 replaces it with SQLite.
TASKS = [
    {"id": 1, "title": "Prepare Day 21 slides", "priority": "high", "done": False},
    {"id": 2, "title": "Review checkpoint 4 submissions", "priority": "medium", "done": False},
    {"id": 3, "title": "Book the lab room", "priority": "low", "done": True},
]


@app.get("/")
def root():
    return {"message": "TaskFlow API is running. See /docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tasks")
def list_tasks(done: bool | None = None, priority: str | None = None, limit: int = 10):
    """Query parameters come after the ? in the URL: /tasks?done=false&priority=high"""
    result = TASKS
    if done is not None:
        result = [t for t in result if t["done"] == done]
    if priority:
        result = [t for t in result if t["priority"] == priority]
    return result[:limit]


@app.get("/tasks/{task_id}")
def get_task(task_id: int):
    """Path parameters are part of the URL itself: /tasks/2. FastAPI converts '2' to int 2."""
    for task in TASKS:
        if task["id"] == task_id:
            return task
    raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
