"""Day 15 - Loss curves and the confusion matrix for the digits network."""
from sklearn.datasets import load_digits
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from bootcamp.plots import plt, save

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
sc = StandardScaler().fit(X_train)
mlp = MLPClassifier((64,), alpha=1e-3, max_iter=400, early_stopping=True, random_state=0)
mlp.fit(sc.transform(X_train), y_train)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(mlp.loss_curve_, label="training loss")
ax2 = axes[0].twinx()
ax2.plot(mlp.validation_scores_, color="tab:orange", label="validation accuracy")
axes[0].set_xlabel("epoch")
axes[0].set_title("Training loss and validation accuracy")
axes[0].legend(loc="center right")
ax2.legend(loc="lower right")
ConfusionMatrixDisplay.from_estimator(mlp, sc.transform(X_test), y_test, ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title(f"Test accuracy {mlp.score(sc.transform(X_test), y_test):.3f}")
axes[1].grid(False)
save(fig, __file__, "mlp_digits")
