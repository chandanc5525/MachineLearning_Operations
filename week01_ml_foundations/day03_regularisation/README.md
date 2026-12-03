# Day 3: Polynomial features and regularisation

Handbook: Chapter 3

## Goal

See overfitting happen when features multiply, then control it with Ridge, Lasso and ElasticNet, and choose the penalty strength with cross-validation.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Ridge closed form in NumPy; train/test error and weight size as lambda grows |
| `02_sklearn.py` | Linear vs Ridge vs Lasso vs ElasticNet on 65 polynomial features |
| `03_evaluation.py` | Lasso coefficient path; Ridge validation curve; picking alpha |

## Try it yourself

1. Use Lasso to pick the 5 most useful features, then refit plain linear regression on only those 5. How much R² do you lose?
2. Why must features be scaled before Ridge or Lasso? Run `02_sklearn.py` without `StandardScaler` and explain the change.
3. Try `l1_ratio` of 0.1, 0.5 and 0.9 in ElasticNet. Count the non-zero weights each time.
