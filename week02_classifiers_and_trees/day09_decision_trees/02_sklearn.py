"""Day 9 - DecisionTreeClassifier and a readable tree plot."""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from bootcamp.plots import plt, save

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, stratify=data.target, random_state=42)

tree = DecisionTreeClassifier(max_depth=3, criterion="gini", random_state=0).fit(X_train, y_train)
print("depth-3 tree, test accuracy:", round(tree.score(X_test, y_test), 3))
print(export_text(tree, feature_names=list(data.feature_names), decimals=2))

fig, ax = plt.subplots(figsize=(13, 6))
plot_tree(tree, feature_names=data.feature_names, class_names=data.target_names,
          filled=True, rounded=True, fontsize=8, ax=ax)
save(fig, __file__, "tree_depth3")
