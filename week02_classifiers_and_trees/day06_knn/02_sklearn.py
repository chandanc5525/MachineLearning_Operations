"""Day 6 - KNeighborsClassifier with a scaling pipeline."""
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
for weights in ["uniform", "distance"]:
    for metric in ["euclidean", "manhattan"]:
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights=weights, metric=metric))
        s = cross_val_score(pipe, X, y, cv=5)
        print(f"weights={weights:<9} metric={metric:<10} CV accuracy {s.mean():.3f} +/- {s.std():.3f}")
