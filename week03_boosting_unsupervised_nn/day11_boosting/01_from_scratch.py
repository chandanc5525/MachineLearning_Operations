"""Day 11 - Gradient boosting for regression, from scratch.

Start with a constant prediction. Each round, fit a small tree to the current
residuals (the negative gradient of squared error) and add a shrunken copy.
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from bootcamp.plots import plt, save

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)


class SimpleGBM:
    def __init__(self, n_rounds=200, lr=0.05, depth=2):
        self.n_rounds, self.lr, self.depth = n_rounds, lr, depth

    def fit(self, X, y):
        self.f0 = y.mean()
        self.trees = []
        F = np.full(len(y), self.f0)
        for _ in range(self.n_rounds):
            residual = y - F  # = negative gradient of (1/2)(y - F)^2
            tree = DecisionTreeRegressor(max_depth=self.depth).fit(X, residual)
            F += self.lr * tree.predict(X)
            self.trees.append(tree)
        return self

    def staged_predict(self, X):
        F = np.full(len(X), self.f0)
        for tree in self.trees:
            F = F + self.lr * tree.predict(X)
            yield F


gbm = SimpleGBM().fit(X_train, y_train)
test_rmse = [np.sqrt(np.mean((y_test - F) ** 2)) for F in gbm.staged_predict(X_test)]
train_rmse = [np.sqrt(np.mean((y_train - F) ** 2)) for F in gbm.staged_predict(X_train)]
best = int(np.argmin(test_rmse)) + 1
print(f"RMSE after 1 tree: {test_rmse[0]:.1f}, best {min(test_rmse):.1f} at {best} trees, "
      f"after {len(test_rmse)}: {test_rmse[-1]:.1f}")

fig, ax = plt.subplots()
ax.plot(range(1, len(train_rmse) + 1), train_rmse, label="train")
ax.plot(range(1, len(test_rmse) + 1), test_rmse, label="test")
ax.axvline(best, ls="--", color="grey")
ax.set_xlabel("number of trees")
ax.set_ylabel("RMSE")
ax.set_title("Boosting: each tree corrects the last")
ax.legend()
save(fig, __file__, "boosting_staged_rmse")
