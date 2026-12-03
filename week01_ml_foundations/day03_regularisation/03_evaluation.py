"""Day 3 - Choosing lambda: coefficient paths and validation curves.

1. Lasso coefficient path: how each weight shrinks as alpha grows.
2. Validation curve for Ridge: cross-validated error against alpha.
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, Ridge, lasso_path
from sklearn.model_selection import validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from bootcamp.plots import plt, save

data = load_diabetes()
X = StandardScaler().fit_transform(data.data)
y = data.target - data.target.mean()

# --- Lasso path on the 10 original features ----------------------------------
alphas, coefs, _ = lasso_path(X, y, alphas=np.logspace(-2, 2, 80))
fig, ax = plt.subplots()
for name, path in zip(data.feature_names, coefs):
    ax.plot(alphas, path, label=name)
ax.set_xscale("log")
ax.invert_xaxis()
ax.set_xlabel("alpha (strong penalty on the left)")
ax.set_ylabel("coefficient")
ax.set_title("Lasso path: features drop out one by one")
ax.legend(fontsize=7, ncol=2)
save(fig, __file__, "lasso_path")

# Which 5 features survive longest? (= first to enter as alpha decreases)
entry = [alphas[np.nonzero(c)[0][0]] if np.any(c) else 0 for c in coefs]
order = np.argsort(entry)[::-1][:5]
print("five most useful features (Lasso):", [data.feature_names[i] for i in order])

# --- Validation curve for Ridge on degree-2 features -------------------------
pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge())
alpha_grid = np.logspace(-2, 4, 25)
train_scores, val_scores = validation_curve(
    pipe, data.data, data.target, param_name="ridge__alpha", param_range=alpha_grid,
    cv=5, scoring="neg_mean_squared_error",
)
fig, ax = plt.subplots()
ax.plot(alpha_grid, -train_scores.mean(axis=1), label="train")
ax.plot(alpha_grid, -val_scores.mean(axis=1), label="5-fold validation")
ax.set_xscale("log")
ax.set_xlabel("Ridge alpha")
ax.set_ylabel("MSE")
ax.set_title("Pick alpha where validation error is lowest")
ax.legend()
save(fig, __file__, "ridge_validation_curve")
print("best Ridge alpha:", round(alpha_grid[np.argmax(val_scores.mean(axis=1))], 2))
