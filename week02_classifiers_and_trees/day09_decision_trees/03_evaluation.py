"""Day 9 - Depth, pruning and feature importance."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from bootcamp.plots import plt, save

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, stratify=data.target, random_state=42)

depths = range(1, 16)
train_acc, test_acc = [], []
for d in depths:
    t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train)
    train_acc.append(t.score(X_train, y_train))
    test_acc.append(t.score(X_test, y_test))
fig, ax = plt.subplots()
ax.plot(depths, train_acc, "o-", label="train")
ax.plot(depths, test_acc, "o-", label="test")
ax.set_xlabel("max_depth")
ax.set_ylabel("accuracy")
ax.set_title("Deeper trees memorise the training set")
ax.legend()
save(fig, __file__, "depth_curve")

# Cost-complexity pruning: pick ccp_alpha by cross-validation
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas[:-1]
cv = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X_train, y_train, cv=5).mean()
      for a in alphas]
best_alpha = alphas[int(np.argmax(cv))]
pruned = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=0).fit(X_train, y_train)
print(f"best ccp_alpha {best_alpha:.4f}: {pruned.get_n_leaves()} leaves, test accuracy {pruned.score(X_test, y_test):.3f}")

imp = pd.Series(pruned.feature_importances_, index=data.feature_names).sort_values(ascending=False)
print("\ntop features by impurity decrease:\n", imp.head(5).round(3).to_string())
