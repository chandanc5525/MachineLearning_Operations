"""Day 25 - Background tasks, async endpoints and a full test suite.

main.py now only wires things together; the endpoints live in routers/.
Run:  uvicorn main:app --reload      (from the taskflow folder)
"""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from database import Base, engine
from exceptions import NotTaskOwnerError, TaskNotFoundError
from middleware import request_context
from routers import auth, demo, tasks

Base.metadata.create_all(bind=engine)

app = FastAPI(title="TaskFlow API", version="0.5.0")
app.middleware("http")(request_context)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,  # browsers on these origins may call the API
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(TaskNotFoundError)
def not_found(request: Request, exc: TaskNotFoundError):
    return JSONResponse(status_code=404, content={"error": "not_found", "detail": f"Task {exc.task_id} not found"})


@app.exception_handler(NotTaskOwnerError)
def not_owner(request: Request, exc: NotTaskOwnerError):
    # 404 rather than 403, so other users cannot even learn that the task exists
    return JSONResponse(status_code=404, content={"error": "not_found", "detail": "Task not found"})


@app.exception_handler(RequestValidationError)
def validation_error(request: Request, exc: RequestValidationError):
    problems = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "detail": problems})


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok", "version": app.version}


app.include_router(auth.router)
app.include_router(tasks.router)
app.include_router(demo.router)
