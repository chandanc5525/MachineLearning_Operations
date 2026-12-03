# Day 6: K-Nearest Neighbours

Handbook: Chapter 6

## Goal

Understand a model with no training step, see why scaling is essential for any distance-based method, and pick k with cross-validation.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | KNN class in NumPy with Euclidean and Manhattan distance; the effect of scaling |
| `02_sklearn.py` | `KNeighborsClassifier` with uniform vs distance weighting and two metrics |
| `03_evaluation.py` | Accuracy against k; decision boundaries for k = 1, 15 and 100 |

## Try it yourself

1. Time the scratch KNN on 10,000 rows. Why does prediction get slow as data grows?
2. Add 20 columns of random noise to `wine`. What happens to KNN accuracy, and what does that say about irrelevant features?
3. Use `KNeighborsRegressor` on `diabetes`. Compare its RMSE with linear regression from Day 2.
