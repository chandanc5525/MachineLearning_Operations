"""Middleware runs around every request: before the endpoint, and after it."""
import logging
import time
import uuid

from fastapi import Request

log = logging.getLogger("taskflow")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    log.info("%s %s -> %s in %.1f ms [%s]", request.method, request.url.path, response.status_code, ms, request_id)
    return response
