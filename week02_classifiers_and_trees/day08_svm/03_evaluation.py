"""Day 8 - Grid search over C and gamma, shown as a heatmap."""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from bootcamp.plots import plt, save

X, y = make_moons(400, noise=0.25, random_state=1)
Cs = np.logspace(-2, 3, 6)
gammas = np.logspace(-2, 2, 5)
search = GridSearchCV(
    make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    {"svc__C": Cs, "svc__gamma": gammas}, cv=5,
).fit(X, y)
scores = search.cv_results_["mean_test_score"].reshape(len(Cs), len(gammas))
print("best params:", {k: float(v) for k, v in search.best_params_.items()},
      "CV accuracy:", round(search.best_score_, 3))

fig, ax = plt.subplots(figsize=(6, 4.5))
im = ax.imshow(scores, cmap="viridis", origin="lower")
ax.set_xticks(range(len(gammas)), [f"{g:g}" for g in gammas])
ax.set_yticks(range(len(Cs)), [f"{c:g}" for c in Cs])
ax.set_xlabel("gamma")
ax.set_ylabel("C")
for i in range(len(Cs)):
    for j in range(len(gammas)):
        shade = "black" if scores[i, j] > scores.mean() else "white"  # readable on light and dark cells
        ax.text(j, i, f"{scores[i, j]:.2f}", ha="center", va="center", color=shade, fontsize=8)
ax.set_title("5-fold CV accuracy")
ax.grid(False)
fig.colorbar(im)
save(fig, __file__, "svm_grid_heatmap")
