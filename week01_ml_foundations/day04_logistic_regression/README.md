# Day 4: Logistic regression

Handbook: Chapter 4

## Goal

Build a probability model with the sigmoid and log-loss, read its coefficients as odds ratios, extend it to many classes with softmax, and choose a threshold based on the cost of each mistake.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Sigmoid, log-loss and gradient descent in NumPy on `breast_cancer` |
| `02_sklearn.py` | `LogisticRegression` binary and multi-class; odds-ratio reading of coefficients |
| `03_evaluation.py` | Confusion matrix; missed cancers vs false alarms as the threshold moves |

## Try it yourself

1. Move the threshold from 0.5 to 0.3. How many extra false alarms do you accept to catch the missed cancers?
2. Set `C=0.01` and `C=100` in `02_sklearn.py`. What does `C` control, and how is it related to lambda from Day 3?
3. Explain in one sentence why we do not use MSE as the loss for logistic regression.
