"""Day 2 - Evaluating a regression model.

MAE, RMSE and R^2, plus the two plots worth checking every time:
predicted vs actual, and residuals vs predicted.
"""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from bootcamp.plots import plt, save

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
baseline = np.sqrt(mean_squared_error(y_test, np.full_like(y_test, y_train.mean())))
print(f"MAE  : {mae:6.1f}")
print(f"RMSE : {rmse:6.1f}   (always-predict-the-mean baseline: {baseline:.1f})")
print(f"R^2  : {r2:6.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(y_test, pred, s=14, alpha=0.7)
lims = [y.min(), y.max()]
axes[0].plot(lims, lims, "--", color="grey")
axes[0].set_xlabel("actual")
axes[0].set_ylabel("predicted")
axes[0].set_title("Predicted vs actual")

resid = y_test - pred
axes[1].scatter(pred, resid, s=14, alpha=0.7)
axes[1].axhline(0, color="grey", ls="--")
axes[1].set_xlabel("predicted")
axes[1].set_ylabel("residual (actual - predicted)")
axes[1].set_title("Residuals should look like random noise")
save(fig, __file__, "regression_diagnostics")
