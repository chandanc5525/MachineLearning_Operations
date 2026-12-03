"""Day 4 - Logistic regression from scratch.

p = sigmoid(Xw), trained by gradient descent on log-loss.
The gradient (1/n) X^T (p - y) has exactly the same shape as the
linear-regression gradient; only the prediction function changed.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from bootcamp.plots import plt, save

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y  # make 1 = malignant, the class we care about catching
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_train)
Xtr = np.c_[np.ones(len(X_train)), scaler.transform(X_train)]
Xte = np.c_[np.ones(len(X_test)), scaler.transform(X_test)]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(X, y, lr=0.1, epochs=2000, lam=0.01):
    w = np.zeros(X.shape[1])
    losses = []
    for _ in range(epochs):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) / len(y)
        grad[1:] += lam * w[1:]  # small L2 penalty, not on the bias
        w -= lr * grad
        losses.append(log_loss(y, p))
    return w, losses


w, losses = fit(Xtr, y_train)
p_test = sigmoid(Xte @ w)
pred = (p_test >= 0.5).astype(int)
print("test accuracy:", round((pred == y_test).mean(), 3))
print("test log-loss:", round(log_loss(y_test, p_test), 4))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
z = np.linspace(-8, 8, 200)
axes[0].plot(z, sigmoid(z))
axes[0].axhline(0.5, ls="--", color="grey")
axes[0].set_title("Sigmoid turns any score into a probability")
axes[0].set_xlabel("z = w.x + b")
axes[0].set_ylabel("p(malignant)")
axes[1].plot(losses)
axes[1].set_title("Log-loss during training")
axes[1].set_xlabel("epoch")
save(fig, __file__, "sigmoid_and_loss")
