"""Day 8 - Linear SVM from scratch with sub-gradient descent on hinge loss.

Objective:  (1/2)||w||^2 + C * sum max(0, 1 - y_i (w.x_i + b)),  labels in {-1, +1}.
Points outside the margin contribute nothing; only the support vectors pull on w.
"""
import numpy as np
from sklearn.datasets import make_blobs

from bootcamp.plots import plt, save

X, y = make_blobs(n_samples=120, centers=2, cluster_std=1.0, random_state=6)
y = np.where(y == 0, -1, 1)


def train_linear_svm(X, y, C=1.0, lr=0.001, epochs=20000):
    n, p = X.shape
    w, b = np.zeros(p), 0.0
    for _ in range(epochs):
        margins = y * (X @ w + b)
        inside = margins < 1  # points on the wrong side of the margin
        grad_w = w - C * (y[inside, None] * X[inside]).sum(axis=0)
        grad_b = -C * y[inside].sum()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


w, b = train_linear_svm(X, y)
pred = np.sign(X @ w + b)
print("training accuracy:", (pred == y).mean())
print("margin width 2/||w|| =", round(2 / np.linalg.norm(w), 3))

# Check against scikit-learn's exact solver (it solves the dual problem)
from sklearn.svm import SVC  # noqa: E402
ref = SVC(kernel="linear", C=1.0).fit(X, y)
print("scikit-learn margin    =", round(2 / np.linalg.norm(ref.coef_), 3), "(sub-gradient gets close, not exact)")
support = np.abs(y * (X @ w + b) - 1) < 0.15
print("approx. support vectors:", int(support.sum()))

fig, ax = plt.subplots()
ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=18)
xs = np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 100)
for offset, style in [(0, "-"), (1, "--"), (-1, "--")]:
    ax.plot(xs, (offset - b - w[0] * xs) / w[1], style, color="black", lw=1)
ax.scatter(X[support, 0], X[support, 1], s=120, facecolors="none", edgecolors="black", label="support vectors")
ax.set_ylim(X[:, 1].min() - 1, X[:, 1].max() + 1)
ax.set_title("Linear SVM: the widest road between the classes")
ax.legend()
save(fig, __file__, "svm_margin")
