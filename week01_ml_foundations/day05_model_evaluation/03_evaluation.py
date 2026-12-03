"""Day 5 - ROC and precision-recall curves.

ROC-AUC measures ranking quality across every threshold. The PR curve is
more honest when the positive class is rare.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bootcamp.plots import plt, save

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)

models = {
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random forest": RandomForestClassifier(n_estimators=200, random_state=0),
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, m in models.items():
    m.fit(X_train, y_train)
    RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=axes[0])
    PrecisionRecallDisplay.from_estimator(m, X_test, y_test, name=name, ax=axes[1])
axes[0].plot([0, 1], [0, 1], "--", color="grey")
axes[0].set_title("ROC curve")
axes[1].set_title("Precision-recall curve")
save(fig, __file__, "roc_and_pr")
