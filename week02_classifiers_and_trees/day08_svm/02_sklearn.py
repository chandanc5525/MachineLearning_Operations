"""Day 8 - SVC with linear and RBF kernels on data no straight line can split."""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from bootcamp.plots import plt, save

X, y = make_moons(400, noise=0.2, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
configs = [("linear", dict(kernel="linear", C=1)),
           ("RBF, C=1", dict(kernel="rbf", C=1, gamma=1)),
           ("RBF, C=1000, gamma=20", dict(kernel="rbf", C=1000, gamma=20))]
for ax, (title, params) in zip(axes, configs):
    clf = make_pipeline(StandardScaler(), SVC(**params)).fit(X_train, y_train)
    zz = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz > 0, alpha=0.25, cmap="coolwarm")
    ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=0.8)
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=8, cmap="coolwarm")
    ax.set_title(f"{title}\ntrain {clf.score(X_train, y_train):.2f} / test {clf.score(X_test, y_test):.2f}")
    ax.grid(False)
    print(f"{title:<24} train {clf.score(X_train, y_train):.3f}  test {clf.score(X_test, y_test):.3f}  "
          f"support vectors {clf[-1].n_support_.sum()}")
save(fig, __file__, "svm_kernels")
