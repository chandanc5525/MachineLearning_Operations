"""Day 10 - BaggingClassifier and RandomForestClassifier, with the OOB score."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, stratify=data.target, random_state=3)

bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, oob_score=True, random_state=0)
rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=0)
for name, m in [("bagging", bag), ("random forest", rf)]:
    m.fit(X_train, y_train)
    print(f"{name:<14} OOB accuracy {m.oob_score_:.3f}   test accuracy {m.score(X_test, y_test):.3f}")

perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=0)
imp = pd.Series(perm.importances_mean, index=data.feature_names).sort_values(ascending=False)
print("\npermutation importance (drop in accuracy when a feature is shuffled):")
print(imp.head(6).round(4).to_string())
