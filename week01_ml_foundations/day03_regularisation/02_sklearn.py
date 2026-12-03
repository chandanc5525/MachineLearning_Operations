"""Day 3 - Ridge, Lasso and ElasticNet in scikit-learn.

Note: scikit-learn calls lambda `alpha`. Lasso sets some weights to exactly
zero, which makes it a feature selector as well as a model.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

models = {
    "Linear (no penalty)": LinearRegression(),
    "Ridge alpha=10": Ridge(alpha=10),
    "Lasso alpha=1": Lasso(alpha=1, max_iter=50_000),
    "ElasticNet alpha=0.5": ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=50_000),
}
rows = []
for name, reg in models.items():
    pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), reg)
    pipe.fit(X_train, y_train)
    coef = pipe[-1].coef_
    rows.append({
        "model": name,
        "train R2": pipe.score(X_train, y_train),
        "test R2": pipe.score(X_test, y_test),
        "non-zero weights": int(np.sum(np.abs(coef) > 1e-6)),
    })
print(pd.DataFrame(rows).round(3).to_string(index=False))
