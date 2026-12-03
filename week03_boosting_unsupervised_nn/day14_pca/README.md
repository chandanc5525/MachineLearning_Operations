# Day 14: PCA and dimensionality reduction

Handbook: Chapter 14

## Goal

Find the directions in which data actually varies, compress 64 features to a handful with little loss, and know when to use PCA and when to use t-SNE.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Covariance, `np.linalg.eigh`, explained variance, projection and reconstruction |
| `02_sklearn.py` | PCA vs t-SNE scatter of the `digits` dataset |
| `03_evaluation.py` | Scree plot; classifier accuracy as components are dropped |

## Try it yourself

1. How many components keep 95% of the variance? Train on just those and compare speed and accuracy with all 64.
2. Reshape the first 3 eigenvectors to 8×8 and plot them as images. What do they look like?
3. Why must you fit PCA on training data only, then transform the test data?
