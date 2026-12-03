"""Run every lesson script in weeks 1-3 and every test suite, and report what passed.

Useful before a batch starts (does everything still run on this machine?) and in CI.
    python scripts/run_all_lessons.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ML_WEEKS = ["week01_ml_foundations", "week02_classifiers_and_trees", "week03_boosting_unsupervised_nn"]
TEST_DIRS = [
    ROOT / "week04_streamlit" / "day20_testing_and_polish",
    ROOT / "week05_fastapi" / "day25_async_and_testing" / "taskflow",
    ROOT / "week06_integration_and_deployment" / "churn_app",
]

results = []
scripts = sorted(p for w in ML_WEEKS for p in (ROOT / w).glob("day*/*.py"))
# Day 12 training must run before the Day 12 evaluation and the Week 4/6 apps
scripts.sort(key=lambda p: (p.parent.name, "01_train" not in p.name, p.name))

for script in scripts:
    start = time.perf_counter()
    r = subprocess.run([sys.executable, str(script)], cwd=ROOT, capture_output=True, text=True)
    results.append((str(script.relative_to(ROOT)), r.returncode == 0, time.perf_counter() - start, r.stderr))

for folder in TEST_DIRS:
    start = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"] + (["test_apps.py"] if "day20" in str(folder) else []),
                       cwd=folder, capture_output=True, text=True)
    results.append((f"pytest {folder.relative_to(ROOT)}", r.returncode == 0, time.perf_counter() - start,
                    r.stdout[-800:]))

width = max(len(name) for name, *_ in results)
for name, ok, secs, _ in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {secs:5.1f}s")
failed = [(n, err) for n, ok, _, err in results if not ok]
for name, err in failed:
    print(f"\n--- {name} ---\n{err[-1500:]}")
print(f"\n{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
