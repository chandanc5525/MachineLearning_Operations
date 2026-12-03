# Day 8: Support Vector Machines

Handbook: Chapter 8

## Goal

Understand the maximum-margin idea and the hinge loss, use kernels for curved boundaries, and tune C and gamma together.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Linear SVM trained by sub-gradient descent; margin lines and support vectors |
| `02_sklearn.py` | `SVC` with linear and RBF kernels on `make_moons`; under- and over-fitting |
| `03_evaluation.py` | Grid search over C and gamma; accuracy heatmap |

## Try it yourself

1. In `03_evaluation.py`, find a (C, gamma) pair that overfits. Explain why using the decision boundary.
2. Train `SVC(probability=True)` and compare its `predict_proba` with logistic regression on `breast_cancer`.
3. Time `SVC` on 2,000 and then 20,000 rows. Why do SVMs struggle with very large datasets?
