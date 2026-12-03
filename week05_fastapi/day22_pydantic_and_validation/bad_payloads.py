"""Day 22 lab - send bad payloads and read every 422.

Uses TestClient, so no server needs to be running:
    python bad_payloads.py      (from this folder)
"""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
BAD = [
    {},                                              # title missing
    {"title": "ab"},                                 # too short
    {"title": "x" * 101},                            # too long
    {"title": "Valid title", "priority": "urgent"},  # not in the enum
    {"title": "Valid title", "estimate_hours": 0},   # must be > 0
    {"title": "Valid title", "estimate_hours": 100}, # must be <= 40
    {"title": "Valid title", "tags": ["a"] * 6},     # max 5 tags
    {"title": 123},                                  # wrong type
    {"title": "Valid title", "estimate_hours": "two"},
    "just a string",                                 # not an object at all
]
for body in BAD:
    r = client.post("/tasks", json=body)
    first = r.json()["detail"][0]
    print(f"{r.status_code}  {str(body)[:45]:<47} -> {first['loc']} {first['msg']}")

ok = client.post("/tasks", json={"title": "Prepare Day 22 slides", "priority": "high"})
print("\nvalid ->", ok.status_code, ok.json())
