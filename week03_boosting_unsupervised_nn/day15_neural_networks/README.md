# Day 15: Neural network basics, plus checkpoint 3

Handbook: Chapter 15

## Goal

See a neuron as logistic regression, stack neurons into layers, train them with backpropagation, and use `MLPClassifier` responsibly.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Forward pass, backpropagation and gradient descent for a 2-layer network on XOR |
| `02_sklearn.py` | `MLPClassifier` on `digits` with three network sizes |
| `03_evaluation.py` | Loss and validation curves; confusion matrix |

## Checkpoint 3 (75 minutes): end-to-end ML mini project

Pick one dataset (churn, `wine`, or one from your own field) and deliver:

1. A short EDA covering shape, missing values, target balance and 3 useful plots
2. One `Pipeline` with preprocessing and model
3. At least 3 models compared with stratified 5-fold CV on the right metric
4. A tuned final model saved with `joblib`, plus a metadata JSON like `models/churn_pipeline.json`
5. A one-page report: problem, metric, result, top drivers, and the next step

Keep the saved model. You will serve it through the API in Week 6.
