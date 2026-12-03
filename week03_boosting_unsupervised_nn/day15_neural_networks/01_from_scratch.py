"""Day 15 - A two-layer neural network from scratch, solving XOR.

No straight line separates XOR, so logistic regression fails. One hidden
layer with a non-linear activation solves it.
Forward:   h = relu(X W1 + b1),  p = sigmoid(h W2 + b2)
Backward:  chain rule, layer by layer (backpropagation)
"""
import numpy as np

from bootcamp.plots import plt, save

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

rng = np.random.default_rng(1)
hidden = 8
W1 = rng.normal(0, 1, (2, hidden))
b1 = np.zeros((1, hidden))
W2 = rng.normal(0, 1, (hidden, 1))
b2 = np.zeros((1, 1))


def relu(z):
    return np.maximum(0, z)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


lr, losses = 0.1, []
for epoch in range(5000):
    # forward pass
    z1 = X @ W1 + b1
    h = relu(z1)
    p = sigmoid(h @ W2 + b2)
    loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
    losses.append(loss)

    # backward pass
    dz2 = (p - y) / len(X)  # sigmoid + log-loss gives this simple form
    dW2, db2 = h.T @ dz2, dz2.sum(axis=0, keepdims=True)
    dz1 = (dz2 @ W2.T) * (z1 > 0)  # ReLU derivative is 1 where z > 0
    dW1, db1 = X.T @ dz1, dz1.sum(axis=0, keepdims=True)

    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

print("final loss:", round(losses[-1], 4))
print("predictions:", p.ravel().round(3), "-> rounded", (p.ravel() > 0.5).astype(int), "target", y.ravel().astype(int))

fig, ax = plt.subplots()
ax.plot(losses)
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("log-loss")
ax.set_title("2-layer network learning XOR")
save(fig, __file__, "xor_loss")
