# Day 21: APIs, HTTP, first app and routing

Handbook: Chapter 21 · Repo chapters: `Module01/Introduction.md`, `01_introduction_and_setup.md`, `02_path_operations_and_parameters.md`

## Goal

Explain the client-server request/response cycle, start a FastAPI app with uvicorn, use the automatic docs, and read data from path and query parameters.

## Files

| File | What it shows |
| --- | --- |
| `main.py` | `/`, `/health`, `/tasks` with query filters, `/tasks/{task_id}` with a 404 |
| `call_api.py` | Calling the API with `requests`: params, JSON, status codes |

```bash
cd week05_fastapi/day21_first_app_and_routing
uvicorn main:app --reload
# in a second terminal
python call_api.py
```

## Try it yourself

1. Add `GET /tasks/count` that returns how many tasks are open and done. Where must it sit relative to `/tasks/{task_id}`, and why?
2. Call `/tasks/abc`. Read the 422 response. Who produced it?
3. Use your browser's network tab on `/docs` to see the raw HTTP request and response.
