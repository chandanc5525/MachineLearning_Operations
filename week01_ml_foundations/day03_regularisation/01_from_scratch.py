"""Day 3 - Ridge regression from scratch.

Ridge adds lambda * ||w||^2 to the MSE. The closed form becomes
    w = (X^T X + lambda I)^-1 X^T y
and the extra lambda on the diagonal shrinks every weight towards zero.
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Degree-2 features: 10 columns become 65, enough to overfit 300 rows
poly = PolynomialFeatures(degree=2, include_bias=False)
scaler = StandardScaler()
Xtr = scaler.fit_transform(poly.fit_transform(X_train))
Xte = scaler.transform(poly.transform(X_test))
print("features after expansion:", Xtr.shape[1])

y_mean = y_train.mean()  # centre y so we do not penalise the intercept


def ridge_fit(X, y, lam):
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ (y - y_mean))


def mse(a, b):
    return np.mean((a - b) ** 2)


print(f"{'lambda':>8} {'train MSE':>10} {'test MSE':>10} {'||w||':>8}")
for lam in [0, 1, 10, 100, 1000]:
    w = ridge_fit(Xtr, y_train, lam)
    print(f"{lam:>8} {mse(y_train, Xtr @ w + y_mean):>10.0f} {mse(y_test, Xte @ w + y_mean):>10.0f} "
          f"{np.linalg.norm(w):>8.1f}")
