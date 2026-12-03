"""Day 1 - Underfitting and overfitting, seen with your own eyes.

We fit polynomials of growing degree to noisy points from a sine curve and
watch training error keep falling while test error turns back up.
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from bootcamp.plots import plt, save

rng = np.random.default_rng(1)


def true_f(x):
    return np.sin(2 * np.pi * x)


x_train = np.sort(rng.uniform(0, 1, 20))
y_train = true_f(x_train) + rng.normal(0, 0.25, x_train.size)
x_test = rng.uniform(0, 1, 200)
y_test = true_f(x_test) + rng.normal(0, 0.25, x_test.size)
grid = np.linspace(0, 1, 300)

# --- Figure 1: three fits side by side ---------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, degree, label in zip(axes, [1, 4, 15], ["underfit", "good fit", "overfit"]):
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(x_train[:, None], y_train)
    ax.scatter(x_train, y_train, s=18, color="black", label="training points")
    ax.plot(grid, true_f(grid), "--", color="grey", label="true curve")
    ax.plot(grid, model.predict(grid[:, None]), color="tab:blue", label=f"degree {degree}")
    ax.set_ylim(-2, 2)
    ax.set_title(f"Degree {degree}: {label}")
axes[0].legend(fontsize=8, loc="lower left")
save(fig, __file__, "fits_by_degree")

# --- Figure 2: train vs test error by degree --------------------------------
degrees = range(1, 16)
train_err, test_err = [], []
for d in degrees:
    model = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x_train[:, None], y_train)
    train_err.append(mean_squared_error(y_train, model.predict(x_train[:, None])))
    test_err.append(mean_squared_error(y_test, model.predict(x_test[:, None])))

fig, ax = plt.subplots()
ax.plot(degrees, train_err, "o-", label="train error")
ax.plot(degrees, test_err, "o-", label="test error")
ax.set_yscale("log")
ax.set_xlabel("polynomial degree (model complexity)")
ax.set_ylabel("mean squared error (log scale)")
ax.set_title("Training error keeps falling; test error turns back up")
ax.legend()
save(fig, __file__, "train_vs_test_error")

best = int(np.argmin(test_err)) + 1
print(f"lowest test error at degree {best}: {min(test_err):.3f}")
