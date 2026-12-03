"""Day 11 - AdaBoost and GradientBoosting in scikit-learn."""
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

Xc, yc = load_breast_cancer(return_X_y=True)
stump = DecisionTreeClassifier(max_depth=1)
print("single stump      CV accuracy:", round(cross_val_score(stump, Xc, yc, cv=5).mean(), 3))
ada = AdaBoostClassifier(estimator=stump, n_estimators=200, learning_rate=0.5, random_state=0)
print("AdaBoost (200)    CV accuracy:", round(cross_val_score(ada, Xc, yc, cv=5).mean(), 3))

Xr, yr = load_diabetes(return_X_y=True)
for name, m in [
    ("linear regression", LinearRegression()),
    ("random forest", RandomForestRegressor(300, min_samples_leaf=5, random_state=0)),
    ("gradient boosting", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2,
                                                    subsample=0.8, random_state=0)),
]:
    rmse = -cross_val_score(m, Xr, yr, cv=5, scoring="neg_root_mean_squared_error").mean()
    print(f"{name:<18} CV RMSE: {rmse:.1f}")
