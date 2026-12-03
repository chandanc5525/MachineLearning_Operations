"""Day 1 - Why we hold data back.

A model is judged on data it has never seen. This script shows how the score
on training data can look far better than the score on new data.
"""
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"train rows: {len(X_train)}, test rows: {len(X_test)}")

# A very deep tree can memorise the training set
model = DecisionTreeRegressor(random_state=0).fit(X_train, y_train)

train_mse = mean_squared_error(y_train, model.predict(X_train))
test_mse = mean_squared_error(y_test, model.predict(X_test))
print(f"train MSE: {train_mse:8.1f}   <- looks perfect")
print(f"test  MSE: {test_mse:8.1f}   <- what a user would actually see")

# Same idea, with the tree limited to depth 3
small = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_train, y_train)
print(f"\ndepth-3 tree  train MSE: {mean_squared_error(y_train, small.predict(X_train)):8.1f}")
print(f"depth-3 tree  test  MSE: {mean_squared_error(y_test, small.predict(X_test)):8.1f}")
