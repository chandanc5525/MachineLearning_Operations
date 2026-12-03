"""Day 1 - NumPy and pandas warm-up.

Everything we do for the next three weeks is matrix maths on arrays and
tables. Run this file top to bottom and read the printed output alongside
the code.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes

# --- NumPy: vectors and matrices ---------------------------------------------
x = np.array([2.0, 4.0, 6.0])
w = np.array([0.5, -1.0, 2.0])
print("x . w (dot product)          =", x @ w)

X = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)  # 3 rows (samples), 2 columns (features)
print("X shape                       =", X.shape)
print("column means                  =", X.mean(axis=0))
print("X transpose @ X               =\n", X.T @ X)

# Broadcasting: subtract the column mean from every row in one line
X_centred = X - X.mean(axis=0)
print("centred X                     =\n", X_centred)

# Vectorised maths is much faster than Python loops
big = np.random.default_rng(0).normal(size=1_000_000)
print("mean / std of 1M numbers      =", big.mean().round(4), big.std().round(4))

# --- pandas: the diabetes dataset -------------------------------------------
data = load_diabetes(as_frame=True)
df = data.frame
print("\nDiabetes data:", df.shape[0], "rows,", df.shape[1], "columns")
print(df.head())
print("\nMissing values per column:\n", df.isna().sum().to_string())
print("\nTarget summary:\n", df["target"].describe().round(1).to_string())

# Correlation of each feature with the target, strongest first
corr = df.corr()["target"].drop("target").sort_values(key=abs, ascending=False)
print("\nCorrelation with target:\n", corr.round(3).to_string())
