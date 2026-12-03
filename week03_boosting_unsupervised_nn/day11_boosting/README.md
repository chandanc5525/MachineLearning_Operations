# Day 11: Boosting (AdaBoost and gradient boosting)

Handbook: Chapter 11

## Goal

Understand boosting as "each new model fixes the previous ones' mistakes", implement gradient boosting with residual-fitting trees, and balance learning rate against the number of trees.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Gradient boosting for regression in about 25 lines; staged train/test RMSE |
| `02_sklearn.py` | AdaBoost on decision stumps; gradient boosting vs random forest vs linear regression |
| `03_evaluation.py` | Test RMSE against number of trees for three learning rates |

## Try it yourself

1. In the scratch version, change `depth` from 2 to 6. What happens to the test curve?
2. Add `subsample=0.5` (stochastic gradient boosting) to the scikit-learn model. Does it help?
3. Explain the difference between bagging and boosting in terms of bias and variance.
