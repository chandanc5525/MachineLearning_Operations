"""Copy the trained model from the bootcamp repo into this project and print the pins to use.

    python scripts/export_model.py ../../models
"""
import json
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "../../models")
dst = Path(__file__).resolve().parents[1] / "models"
dst.mkdir(exist_ok=True)
for name in ["churn_pipeline.joblib", "churn_pipeline.json"]:
    shutil.copy2(src / name, dst / name)
    print("copied", name)

versions = json.loads((dst / "churn_pipeline.json").read_text()).get("library_versions", {})
print("\nMake sure api/requirements.txt pins:")
for lib, v in versions.items():
    print(f"  {lib}=={v}")
