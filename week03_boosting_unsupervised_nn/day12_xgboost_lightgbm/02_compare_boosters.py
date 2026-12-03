"""Day 12 - scikit-learn GBM vs XGBoost vs LightGBM on the churn data, with early stopping."""
import time
import warnings

import lightgbm as lgb
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from bootcamp.data import CHURN_CATEGORICAL, CHURN_NUMERIC, CHURN_TARGET, load_churn

df = load_churn()
X = pd.get_dummies(df[CHURN_NUMERIC + CHURN_CATEGORICAL], dtype=float)
y = df[CHURN_TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=0)

# LightGBM 4.7+ prefers eval_X/eval_y; eval_set still works and also runs on older versions
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

rows = []

t = time.perf_counter()
hgb = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, early_stopping=True,
                                     validation_fraction=0.2, random_state=0).fit(X_tr, y_tr)
rows.append(("sklearn HistGradientBoosting", hgb.n_iter_, roc_auc_score(y_te, hgb.predict_proba(X_te)[:, 1]),
             time.perf_counter() - t))

t = time.perf_counter()
xgb = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3, early_stopping_rounds=50,
                    eval_metric="auc", random_state=0).fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
rows.append(("XGBoost", xgb.best_iteration + 1, roc_auc_score(y_te, xgb.predict_proba(X_te)[:, 1]),
             time.perf_counter() - t))

t = time.perf_counter()
lgbm = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=15, random_state=0, verbose=-1)
lgbm.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="auc",
         callbacks=[lgb.early_stopping(50, verbose=False)])
rows.append(("LightGBM", lgbm.best_iteration_, roc_auc_score(y_te, lgbm.predict_proba(X_te)[:, 1]),
             time.perf_counter() - t))

print(pd.DataFrame(rows, columns=["model", "trees used", "test ROC-AUC", "seconds"]).round(3).to_string(index=False))
