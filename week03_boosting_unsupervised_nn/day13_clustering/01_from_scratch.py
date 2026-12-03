"""Day 13 - K-Means from scratch.

Repeat two steps until nothing changes:
  assign  - every point joins its nearest centroid
  update  - every centroid moves to the mean of its points
"""
import numpy as np

from bootcamp.data import load_customers
from bootcamp.plots import plt, save


def kmeans(X, k, n_iter=100, seed=0):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)]
    for it in range(n_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])
        if np.allclose(new, centroids):
            break
        centroids = new
    inertia = ((X - centroids[labels]) ** 2).sum()
    return labels, centroids, inertia, it + 1


df = load_customers()
X = df[["annual_income_k", "spending_score"]].to_numpy()
labels, centroids, inertia, iters = kmeans(X, k=5)
print(f"converged in {iters} iterations, inertia (within-cluster SSE) = {inertia:,.0f}")

fig, ax = plt.subplots()
ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=12)
ax.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=200, color="black")
ax.set_xlabel("annual income (thousands)")
ax.set_ylabel("spending score (1-100)")
ax.set_title("K-Means from scratch, k = 5")
save(fig, __file__, "kmeans_scratch")
