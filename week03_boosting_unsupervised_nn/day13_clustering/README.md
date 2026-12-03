# Day 13: Clustering (K-Means, hierarchical, DBSCAN)

Handbook: Chapter 13

## Goal

Group unlabelled customers, choose the number of clusters with the elbow and silhouette methods, and turn the clusters into segments a business team can act on.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | K-Means assign/update loop in NumPy on the mall-customer data |
| `02_sklearn.py` | `KMeans`, `AgglomerativeClustering` with a dendrogram, `DBSCAN` vs K-Means on moons |
| `03_evaluation.py` | Elbow and silhouette plots; segment profile table |

Data: `bootcamp.data.load_customers()` writes `data/mall_customers.csv` the first time it runs.

## Try it yourself

1. Name each segment from the profile table (e.g. "high income, careful spenders") and suggest one campaign for each.
2. Run the scratch K-Means with 10 different seeds. Do you always get the same answer? What does `n_init` in scikit-learn do about this?
3. Add `age` as a third feature. Does the best k change?
