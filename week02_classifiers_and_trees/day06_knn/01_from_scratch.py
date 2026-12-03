"""Day 6 - K-Nearest Neighbours from scratch.

No training step: store the data, and for each new point find the k closest
stored points and take a majority vote.
"""
from collections import Counter

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class KNN:
    def __init__(self, k=5, metric="euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y)
        return self

    def _distances(self, x):
        diff = self.X - x
        if self.metric == "manhattan":
            return np.abs(diff).sum(axis=1)
        return np.sqrt((diff ** 2).sum(axis=1))

    def predict(self, X):
        out = []
        for x in np.asarray(X):
            nearest = np.argsort(self._distances(x))[: self.k]
            out.append(Counter(self.y[nearest]).most_common(1)[0][0])
        return np.array(out)


X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

raw = KNN(k=5).fit(X_train, y_train)
print("k=5 without scaling, accuracy:", round((raw.predict(X_test) == y_test).mean(), 3))

scaler = StandardScaler().fit(X_train)
scaled = KNN(k=5).fit(scaler.transform(X_train), y_train)
print("k=5 with scaling,    accuracy:", round((scaled.predict(scaler.transform(X_test)) == y_test).mean(), 3))
print("\nWhy? Feature ranges before scaling:")
print("  proline  :", X[:, 12].min(), "to", X[:, 12].max())
print("  hue      :", X[:, 10].min(), "to", X[:, 10].max())
print("Proline dominates every distance until features are put on one scale.")
