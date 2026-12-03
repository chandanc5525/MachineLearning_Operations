"""Day 14 - Scree plot, and how accuracy holds up as components are dropped."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bootcamp.plots import plt, save

X, y = load_digits(return_X_y=True)
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)

ks = [2, 5, 10, 20, 30, 40, 64]
acc = [cross_val_score(make_pipeline(StandardScaler(), PCA(k), LogisticRegression(max_iter=3000)),
                       X, y, cv=5).mean() for k in ks]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].bar(range(1, 21), pca.explained_variance_ratio_[:20], label="per component")
axes[0].plot(range(1, 21), cum[:20], "o-", color="tab:orange", label="cumulative")
axes[0].axhline(0.95, ls="--", color="grey")
axes[0].set_title("Scree plot")
axes[0].set_xlabel("component")
axes[0].legend()
axes[1].plot(ks, acc, "o-")
axes[1].set_title("Logistic regression accuracy vs components")
axes[1].set_xlabel("PCA components kept")
axes[1].set_ylabel("5-fold accuracy")
save(fig, __file__, "scree_and_accuracy")
for k, a in zip(ks, acc):
    print(f"{k:>2} components: accuracy {a:.3f}")
