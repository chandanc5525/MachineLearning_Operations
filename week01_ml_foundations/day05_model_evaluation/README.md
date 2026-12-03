# Day 5: Evaluating models properly, plus checkpoint 1

Handbook: Chapter 5

## Goal

Pick the right metric for the problem, measure it with stratified k-fold cross-validation, and read ROC and precision-recall curves.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Confusion counts, precision, recall, F1 and 5-fold CV written by hand; why accuracy misleads |
| `02_sklearn.py` | `classification_report` and `cross_validate` with five metrics |
| `03_evaluation.py` | ROC and precision-recall curves for two models |

## Checkpoint 1 (60 minutes)

1. Regression: on `diabetes`, compare `LinearRegression`, `Ridge` and `Lasso` with 5-fold CV. Report RMSE and R² as mean ± std.
2. Classification: on `breast_cancer`, train logistic regression and report precision, recall, F1 and ROC-AUC with stratified 5-fold CV.
3. Write half a page: which metric matters most for the cancer problem, and which threshold would you use?
