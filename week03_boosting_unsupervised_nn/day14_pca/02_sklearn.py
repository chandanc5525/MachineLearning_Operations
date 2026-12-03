"""Day 14 - PCA and t-SNE for looking at 64-dimensional data in 2-D.

PCA is linear and fast and can transform new data. t-SNE is only for
visualisation: it does not preserve distances between clusters.
"""
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from bootcamp.plots import plt, save

X, y = load_digits(return_X_y=True)
Z_pca = PCA(2).fit_transform(X)
Z_tsne = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(X)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
for ax, Z, title in [(axes[0], Z_pca, "PCA (2 components)"), (axes[1], Z_tsne, "t-SNE")]:
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=6)
    ax.set_title(title)
    ax.grid(False)
fig.colorbar(sc, ax=axes, label="digit")
save(fig, __file__, "pca_vs_tsne")
