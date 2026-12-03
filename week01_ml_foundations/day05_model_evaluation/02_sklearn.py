"""Day 5 - The same metrics with scikit-learn, plus stratified CV."""
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test), target_names=["benign", "malignant"], digits=3))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)  # keeps class ratio in every fold
res = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
    s = res[f"test_{metric}"]
    print(f"{metric:<10} {s.mean():.3f} +/- {s.std():.3f}")
