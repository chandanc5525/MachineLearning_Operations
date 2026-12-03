"""Day 6 - Choosing k, and seeing the decision boundary change.

Small k: jagged boundary, high variance. Large k: smooth boundary, high bias.
"""
import numpy as np
from sklearn.datasets import load_wine, make_moons
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bootcamp.plots import plt, save

X, y = load_wine(return_X_y=True)
ks = range(1, 31)
scores = [cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X, y, cv=5).mean() for k in ks]
best_k = ks[int(np.argmax(scores))]
fig, ax = plt.subplots()
ax.plot(ks, scores, "o-")
ax.axvline(best_k, ls="--", color="grey")
ax.set_xlabel("k (number of neighbours)")
ax.set_ylabel("5-fold CV accuracy")
ax.set_title(f"Wine: best k = {best_k}")
save(fig, __file__, "accuracy_vs_k")

# Decision boundaries on a 2-D toy problem
Xm, ym = make_moons(300, noise=0.3, random_state=0)
xx, yy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.5, 2, 250))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, k in zip(axes, [1, 15, 100]):
    clf = KNeighborsClassifier(k).fit(Xm, ym)
    zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.25, cmap="coolwarm")
    ax.scatter(Xm[:, 0], Xm[:, 1], c=ym, s=10, cmap="coolwarm")
    ax.set_title(f"k = {k}")
    ax.grid(False)
save(fig, __file__, "knn_boundaries")
print("best k on wine:", best_k, "accuracy:", round(max(scores), 3))
