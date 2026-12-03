"""Day 11 - Learning rate vs number of trees.

A smaller learning rate needs more trees but usually ends at a lower error.
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from bootcamp.plots import plt, save

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

fig, ax = plt.subplots()
for lr in [0.3, 0.1, 0.03]:
    m = GradientBoostingRegressor(n_estimators=500, learning_rate=lr, max_depth=2, random_state=0)
    m.fit(X_train, y_train)
    rmse = [np.sqrt(np.mean((y_test - p) ** 2)) for p in m.staged_predict(X_test)]
    ax.plot(rmse, label=f"learning rate {lr} (best {min(rmse):.1f} at {int(np.argmin(rmse)) + 1})")
ax.set_xlabel("number of trees")
ax.set_ylabel("test RMSE")
ax.set_title("Where adding trees stops helping")
ax.legend()
save(fig, __file__, "lr_vs_trees")
