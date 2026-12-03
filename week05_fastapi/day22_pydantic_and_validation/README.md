# Day 22: Request bodies, response models and validation

Handbook: Chapter 22 · Repo chapters: `03_pydantic_models_and_request_bodies.md`, `04_response_models_and_status_codes.md`, `05_validation_with_query_path_body.md`

## Goal

Describe input and output with separate Pydantic models, return the right status codes, and constrain every input with `Field`, `Query` and `Path`.

## Files

| File | What it shows |
| --- | --- |
| `main.py` | `TaskCreate`, `TaskUpdate`, `TaskOut`; `Enum` field; 201, 204 and 404; PATCH with `exclude_unset` |
| `bad_payloads.py` | Ten invalid bodies and the 422 each one produces |

```bash
cd week05_fastapi/day22_pydantic_and_validation
python bad_payloads.py
uvicorn main:app --reload
```

## Try it yourself

1. Add a `due_date: date | None` field that must not be in the past (hint: `field_validator`, covered properly on Day 26).
2. Why is `PATCH` with `exclude_unset=True` safer than `PUT` for partial updates?
3. Return the internal note by mistake: remove `response_model` and see what leaks.
