"""Day 12 - Explaining the churn model.

Run 01_train_churn_pipeline.py first. This script loads the saved pipeline,
plots its learning curve, and explains it with SHAP (or permutation
importance if SHAP is not installed).
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve, train_test_split

from bootcamp.data import CHURN_CATEGORICAL, CHURN_NUMERIC, CHURN_TARGET, ROOT, load_churn
from bootcamp.plots import plt, save

pipe = joblib.load(ROOT / "models" / "churn_pipeline.joblib")
df = load_churn()
X, y = df[CHURN_NUMERIC + CHURN_CATEGORICAL], df[CHURN_TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

sizes, tr, va = learning_curve(pipe, X_train, y_train, cv=5, scoring="roc_auc",
                               train_sizes=np.linspace(0.1, 1.0, 6), n_jobs=-1)
fig, ax = plt.subplots()
ax.plot(sizes, tr.mean(axis=1), "o-", label="train")
ax.plot(sizes, va.mean(axis=1), "o-", label="cross-validation")
ax.set_xlabel("training rows")
ax.set_ylabel("ROC-AUC")
ax.set_title("Learning curve: would more data help?")
ax.legend()
save(fig, __file__, "learning_curve")

perm = permutation_importance(pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=0)
imp = pd.Series(perm.importances_mean, index=X.columns).sort_values()
fig, ax = plt.subplots()
ax.barh(imp.index, imp.values, color="tab:blue")
ax.set_xlabel("drop in ROC-AUC when the column is shuffled")
ax.set_title("Permutation importance, churn model")
save(fig, __file__, "permutation_importance")
print("permutation importance:\n", imp.sort_values(ascending=False).round(4).to_string())

try:
    import shap

    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    Xt = pre.transform(X_test)
    names = pre.get_feature_names_out()
    sv = shap.TreeExplainer(model).shap_values(Xt)
    shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=12)
    save(plt.gcf(), __file__, "shap_summary")
except ImportError:
    print("shap not installed; skipping the SHAP plot")
