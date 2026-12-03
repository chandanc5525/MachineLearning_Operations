"""Day 4 - LogisticRegression in scikit-learn, binary and multi-class.

For more than two classes scikit-learn uses softmax (multinomial) regression:
one weight vector per class, probabilities that add up to 1.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Binary: breast cancer (1 = malignant after flipping)
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X_train, y_train)
print("breast cancer test accuracy:", round(clf.score(X_test, y_test), 3))

names = load_breast_cancer().feature_names
coef = clf[-1].coef_[0]
top = np.argsort(np.abs(coef))[::-1][:5]
print("strongest features (positive = pushes towards malignant):")
for i in top:
    print(f"  {names[i]:<25} {coef[i]:+.2f}  odds x{np.exp(coef[i]):.2f} per 1 std")

# Multi-class: iris
iris = load_iris()
Xi_train, Xi_test, yi_train, yi_test = train_test_split(
    iris.data, iris.target, test_size=0.3, stratify=iris.target, random_state=0)
soft = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xi_train, yi_train)
print("\niris test accuracy:", round(soft.score(Xi_test, yi_test), 3))
print("first test flower, class probabilities:",
      {str(n): round(float(v), 3) for n, v in zip(iris.target_names, soft.predict_proba(Xi_test[:1])[0])})
