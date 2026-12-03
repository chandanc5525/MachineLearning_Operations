"""Day 10 - Checkpoint 2 starter: six classifiers, one dataset, same CV."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from bootcamp.plots import plt, save

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y  # 1 = malignant
models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "KNN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
    "Gaussian NB": GaussianNB(),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=0),
}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
rows = []
for name, m in models.items():
    r = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "recall", "f1", "roc_auc"])
    rows.append({"model": name, **{k: r[f"test_{k}"].mean() for k in ["accuracy", "recall", "f1", "roc_auc"]},
                 "f1_std": r["test_f1"].std()})
table = pd.DataFrame(rows).sort_values("f1", ascending=False)
print(table.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(table.model, table.f1, xerr=table.f1_std, color="tab:blue")
ax.set_xlim(0.85, 1.0)
ax.invert_yaxis()
ax.set_xlabel("F1 (malignant), mean of 5 folds, error bar = 1 std")
ax.set_title("Same data, same folds, six models")
save(fig, __file__, "model_comparison")
