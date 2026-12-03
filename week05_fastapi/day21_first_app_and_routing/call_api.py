"""Day 21 lab - call an API from Python with requests.

Start the API first (uvicorn main:app --reload), then run this file.
"""
import requests

BASE = "http://127.0.0.1:8000"

r = requests.get(f"{BASE}/health", timeout=5)
print(r.status_code, r.json())

r = requests.get(f"{BASE}/tasks", params={"done": "false"}, timeout=5)
print("open tasks:", [t["title"] for t in r.json()])

r = requests.get(f"{BASE}/tasks/99", timeout=5)
print(r.status_code, r.json())  # 404 with a clear message
