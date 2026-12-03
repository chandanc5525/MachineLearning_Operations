"""Day 15 - MLPClassifier on handwritten digits."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

for layers in [(16,), (64,), (128, 64)]:
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=layers, activation="relu", alpha=1e-3,
                      max_iter=400, early_stopping=True, random_state=0),
    ).fit(X_train, y_train)
    n_params = sum(w.size for w in mlp[-1].coefs_) + sum(b.size for b in mlp[-1].intercepts_)
    print(f"hidden layers {str(layers):<10} parameters {n_params:>6}  test accuracy {mlp.score(X_test, y_test):.3f}")
