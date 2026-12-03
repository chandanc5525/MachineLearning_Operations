"""Day 9 - Decision tree split search from scratch.

For one feature at a time, try every threshold and keep the split with the
largest information gain (drop in entropy). A full tree is this step, repeated.
"""
import numpy as np
import pandas as pd

# Ten loan applications a bank officer has already decided on
loans = pd.DataFrame({
    "income_lakh": [3.5, 12, 6, 2.5, 9, 15, 4, 7.5, 1.8, 11],
    "credit_score": [620, 780, 700, 580, 690, 810, 650, 740, 540, 720],
    "existing_loans": [2, 0, 1, 3, 1, 0, 2, 0, 3, 1],
    "approved": [0, 1, 0, 0, 1, 1, 1, 1, 0, 1],
})


def entropy(y):
    p = np.bincount(y, minlength=2) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def gini(y):
    p = np.bincount(y, minlength=2) / len(y)
    return 1 - np.sum(p ** 2)


def best_split(df, feature, target="approved"):
    y = df[target].values
    parent = entropy(y)
    best = (None, -1.0)
    values = np.sort(df[feature].unique())
    for lo, hi in zip(values[:-1], values[1:]):
        t = (lo + hi) / 2
        left, right = y[df[feature] <= t], y[df[feature] > t]
        child = len(left) / len(y) * entropy(left) + len(right) / len(y) * entropy(right)
        gain = parent - child
        if gain > best[1]:
            best = (t, gain)
    return best


y = loans.approved.values
print(f"root entropy {entropy(y):.3f}, root gini {gini(y):.3f}")
for feat in ["income_lakh", "credit_score", "existing_loans"]:
    t, gain = best_split(loans, feat)
    print(f"{feat:<15} best threshold {t:>6}  information gain {gain:.3f}")
