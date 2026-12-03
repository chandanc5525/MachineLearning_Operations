"""Day 5 - Metrics and k-fold cross-validation written by hand.

Writing them once makes it clear what scikit-learn is doing for us.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def confusion(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp, tn, fp, fn


def metrics(y_true, y_pred):
    tp, tn, fp, fn = confusion(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": float((tp + tn) / len(y_true)), "precision": float(precision),
            "recall": float(recall), "f1": float(f1)}


def k_fold_indices(n, k, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    return np.array_split(idx, k)


X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
folds = k_fold_indices(len(y), k=5)
scores = []
for i, val_idx in enumerate(folds):
    train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X[train_idx], y[train_idx])
    m = metrics(y[val_idx], model.predict(X[val_idx]))
    scores.append(m)
    print(f"fold {i + 1}: " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))

f1s = [s["f1"] for s in scores]
print(f"\nmean F1 = {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}")

# Why accuracy alone misleads: a 'model' that always predicts benign
always_benign = np.zeros_like(y)
print("\nalways-predict-benign:", {k: round(v, 3) for k, v in metrics(y, always_benign).items()})
