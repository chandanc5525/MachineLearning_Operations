"""Day 2 - Linear regression from scratch.

Two ways to find the weights:
  1. the closed-form normal equation  w = (X^T X)^-1 X^T y
  2. gradient descent, which is how almost every model in this course learns
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from bootcamp.plots import plt, save

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardise features so gradient descent behaves (mean 0, std 1)
mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
X_train_s = (X_train - mu) / sigma
X_test_s = (X_test - mu) / sigma


def add_bias(X):
    """Prepend a column of ones so the intercept b is just another weight."""
    return np.c_[np.ones(len(X)), X]


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


# --- 1. Normal equation ------------------------------------------------------
Xb = add_bias(X_train_s)
w_closed = np.linalg.solve(Xb.T @ Xb, Xb.T @ y_train)  # solve() is safer than inv()
print("normal equation  test MSE:", round(mse(y_test, add_bias(X_test_s) @ w_closed), 1))


# --- 2. Gradient descent -----------------------------------------------------
def gradient_descent(X, y, lr=0.1, epochs=20000):
    n, p = X.shape
    w = np.zeros(p)
    history = []
    for _ in range(epochs):
        y_hat = X @ w
        grad = (2 / n) * X.T @ (y_hat - y)  # derivative of MSE with respect to w
        w -= lr * grad
        history.append(mse(y, y_hat))
    return w, history


# s1 and s2 are strongly correlated, so the loss surface is a long narrow
# valley and gradient descent needs many small steps to reach the bottom.
w_gd, history = gradient_descent(Xb, y_train)
print("gradient descent test MSE:", round(mse(y_test, add_bias(X_test_s) @ w_gd), 1))
print("max |difference| between the two weight vectors:", np.abs(w_gd - w_closed).max().round(3))

# --- Learning rate experiment -----------------------------------------------
fig, ax = plt.subplots()
for lr in [0.001, 0.01, 0.1]:
    _, h = gradient_descent(Xb, y_train, lr=lr, epochs=300)
    ax.plot(h, label=f"learning rate {lr}")
ax.set_xlabel("epoch")
ax.set_ylabel("training MSE")
ax.set_yscale("log")
ax.set_title("Gradient descent: effect of the learning rate")
ax.legend()
save(fig, __file__, "learning_rates")
