"""Day 13 - KMeans, hierarchical clustering and DBSCAN.

DBSCAN finds clusters of any shape and labels outliers as -1, which K-Means
cannot do.
"""
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from bootcamp.data import load_customers
from bootcamp.plots import plt, save

df = load_customers()
X = StandardScaler().fit_transform(df[["annual_income_k", "spending_score"]])

km = KMeans(n_clusters=5, n_init=10, random_state=0).fit(X)
agg = AgglomerativeClustering(n_clusters=5, linkage="ward").fit(X)
print("KMeans cluster sizes      :", sorted(int((km.labels_ == c).sum()) for c in range(5)))
print("Agglomerative cluster sizes:", sorted(int((agg.labels_ == c).sum()) for c in range(5)))

fig, ax = plt.subplots(figsize=(8, 3.8))
dendrogram(linkage(X[:150], method="ward"), ax=ax, no_labels=True, color_threshold=6)
ax.set_title("Ward dendrogram (first 150 customers): cut where the vertical gaps are largest")
ax.grid(False)
save(fig, __file__, "dendrogram")

Xm, _ = make_moons(400, noise=0.07, random_state=0)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (name, model) in zip(axes, [("KMeans k=2", KMeans(2, n_init=10, random_state=0)),
                                     ("DBSCAN eps=0.2", DBSCAN(eps=0.2, min_samples=5))]):
    lab = model.fit_predict(Xm)
    ax.scatter(Xm[:, 0], Xm[:, 1], c=lab, cmap="coolwarm", s=10)
    ax.set_title(name)
    ax.grid(False)
save(fig, __file__, "kmeans_vs_dbscan")
