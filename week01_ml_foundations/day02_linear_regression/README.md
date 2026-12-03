# Day 2: Linear regression

Handbook: Chapter 2

## Goal

Fit a linear model two ways (normal equation and gradient descent), get the same weights from scikit-learn, and judge the fit with MAE, RMSE, R² and residual plots.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Normal equation and gradient descent in NumPy; learning-rate comparison |
| `02_sklearn.py` | `LinearRegression` and `SGDRegressor` with scaling; coefficient table |
| `03_evaluation.py` | MAE, RMSE, R², baseline comparison, predicted-vs-actual and residual plots |

## Try it yourself

1. Set the learning rate to 1.5 in `gradient_descent`. What happens to the loss, and why?
2. Remove the feature scaling in `01_from_scratch.py`. How many epochs does gradient descent now need?
3. Which three features have the largest coefficients? Does that match the correlations from Day 1?
