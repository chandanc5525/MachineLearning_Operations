"""Day 12 - A production-style churn pipeline.

One Pipeline object holds preprocessing and the model, so the exact same
transformations run in training, in Streamlit (Week 4) and in FastAPI (Week 6).
The fitted pipeline is saved to models/churn_pipeline.joblib with its metadata.
"""
import json
from datetime import date
from pathlib import Path

import joblib
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from bootcamp.data import CHURN_CATEGORICAL, CHURN_NUMERIC, CHURN_TARGET, ROOT, load_churn

df = load_churn()
X, y = df[CHURN_NUMERIC + CHURN_CATEGORICAL], df[CHURN_TARGET]
print(f"{len(df)} customers, churn rate {y.mean():.1%}")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pre = ColumnTransformer([
    ("num", StandardScaler(), CHURN_NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CHURN_CATEGORICAL),
])
pipe = Pipeline([
    ("pre", pre),
    ("model", XGBClassifier(
        n_estimators=300, eval_metric="logloss", random_state=0, n_jobs=-1,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),  # handle class imbalance
    )),
])

search = RandomizedSearchCV(
    pipe,
    {
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__n_estimators": [150, 300, 500],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__reg_lambda": [0.5, 1, 5],
    },
    n_iter=20, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=0),
    random_state=0, n_jobs=-1,
).fit(X_train, y_train)
best = search.best_estimator_
proba = best.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, proba)
f1 = f1_score(y_test, proba >= 0.5)
print("best params:", search.best_params_)
print(f"CV ROC-AUC {search.best_score_:.3f} | test ROC-AUC {auc:.3f} | test F1 {f1:.3f}")

models_dir = ROOT / "models"
models_dir.mkdir(exist_ok=True)
joblib.dump(best, models_dir / "churn_pipeline.joblib")
meta = {
    "model_name": "churn-xgb",
    "version": "1.0.0",
    "trained_on": str(date.today()),
    "features": {"numeric": CHURN_NUMERIC, "categorical": CHURN_CATEGORICAL},
    "categories": {c: sorted(X[c].unique().tolist()) for c in CHURN_CATEGORICAL},
    "metrics": {"test_roc_auc": round(float(auc), 4), "test_f1": round(float(f1), 4)},
    "threshold": 0.5,
    # A pickled model only loads safely with the same library versions: pin these when deploying
    "library_versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
}
(models_dir / "churn_pipeline.json").write_text(json.dumps(meta, indent=2))
print("saved", Path("models") / "churn_pipeline.joblib", "and metadata json")
