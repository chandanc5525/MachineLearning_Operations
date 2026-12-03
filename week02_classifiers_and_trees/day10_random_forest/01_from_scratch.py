"""Day 10 - Bagging from scratch.

Train B trees, each on a bootstrap sample (rows drawn with replacement), and
let them vote. Averaging many unstable models lowers variance.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=3)
rng = np.random.default_rng(0)


def bagging(X, y, B=50, max_features=None):
    trees = []
    for _ in range(B):
        idx = rng.integers(0, len(X), len(X))  # bootstrap sample
        t = DecisionTreeClassifier(max_features=max_features, random_state=int(rng.integers(1e9)))
        trees.append(t.fit(X[idx], y[idx]))
    return trees


def vote(trees, X):
    votes = np.stack([t.predict(X) for t in trees])
    return (votes.mean(axis=0) >= 0.5).astype(int)


single = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
print("single tree          test accuracy:", round(single.score(X_test, y_test), 3))
for B in [5, 25, 100]:
    acc = (vote(bagging(X_train, y_train, B), X_test) == y_test).mean()
    print(f"bagging, {B:>3} trees    test accuracy: {acc:.3f}")
# Random forest = bagging + a random subset of features at every split
acc = (vote(bagging(X_train, y_train, 100, max_features="sqrt"), X_test) == y_test).mean()
print(f"random forest, 100    test accuracy: {acc:.3f}")

# About 36.8% of rows are left out of each bootstrap sample ("out-of-bag")
idx = rng.integers(0, 1000, 1000)
print("share of rows never drawn in one bootstrap of 1000:", round(1 - len(set(idx)) / 1000, 3))
