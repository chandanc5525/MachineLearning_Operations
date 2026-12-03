"""Day 4 - Confusion matrix and the decision threshold.

In cancer screening a missed malignant case (false negative) is far worse
than a false alarm. Moving the threshold from 0.5 down trades one for the other.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bootcamp.plots import plt, save

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
proba = clf.predict_proba(X_test)[:, 1]

print(f"{'threshold':>9} {'missed cancers (FN)':>20} {'false alarms (FP)':>18} {'accuracy':>9}")
for t in [0.7, 0.5, 0.3, 0.1]:
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"{t:>9} {fn:>20} {fp:>18} {(tp + tn) / len(y_test):>9.3f}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, t in zip(axes, [0.5, 0.3]):
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= t).astype(int), display_labels=["benign", "malignant"],
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"threshold = {t}")
    ax.grid(False)
save(fig, __file__, "confusion_by_threshold")
