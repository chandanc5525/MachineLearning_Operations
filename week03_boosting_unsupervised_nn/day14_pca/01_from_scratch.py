"""Day 14 - PCA from scratch with an eigen-decomposition.

1. centre the data
2. covariance matrix  S = Xc^T Xc / (n - 1)
3. eigenvectors of S are the principal directions; eigenvalues are the variance along them
4. project:  Z = Xc V_k
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X, y = load_digits(return_X_y=True)  # 1797 images, 8x8 = 64 pixel features
Xc = X - X.mean(axis=0)
S = Xc.T @ Xc / (len(X) - 1)
eigvals, eigvecs = np.linalg.eigh(S)  # eigh: for symmetric matrices, sorted ascending
order = np.argsort(eigvals)[::-1]
eigvals, eigvecs = eigvals[order], eigvecs[:, order]

ratio = eigvals / eigvals.sum()
print("variance explained by first 5 components:", ratio[:5].round(3))
k95 = int(np.searchsorted(np.cumsum(ratio), 0.95)) + 1
print(f"components needed for 95% of variance: {k95} of 64")

Z = Xc @ eigvecs[:, :2]
ref = PCA(2).fit_transform(X)
# Signs of eigenvectors are arbitrary, so compare absolute values
print("matches scikit-learn (up to sign):", np.allclose(np.abs(Z), np.abs(ref), atol=1e-6))

# Reconstruction: going back from k components to 64 pixels
for k in [5, 20, k95]:
    Xr = Xc @ eigvecs[:, :k] @ eigvecs[:, :k].T
    print(f"k={k:>2}: mean reconstruction error {np.mean((Xc - Xr) ** 2):.2f}")
