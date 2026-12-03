"""Day 2 - Linear regression with scikit-learn.

Same model as 01_from_scratch.py in a few lines. We compare the coefficients
to confirm both versions learn the same thing.
"""
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_diabetes(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

ols = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
sgd = make_pipeline(StandardScaler(), SGDRegressor(max_iter=2000, random_state=0)).fit(X_train, y_train)

coefs = pd.DataFrame({
    "LinearRegression": ols[-1].coef_,
    "SGDRegressor": sgd[-1].coef_,
}, index=X.columns).round(2)
print(coefs.sort_values("LinearRegression", key=abs, ascending=False))
print("\nintercept:", round(ols[-1].intercept_, 2))
print("test R^2  LinearRegression:", round(ols.score(X_test, y_test), 3))
print("test R^2  SGDRegressor    :", round(sgd.score(X_test, y_test), 3))
