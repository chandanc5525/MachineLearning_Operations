# Day 9: Decision trees

Handbook: Chapter 9

## Goal

Build a tree's first split by hand using entropy and information gain, read a fitted tree, and control overfitting with depth limits and cost-complexity pruning.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Entropy, Gini and best-threshold search on a 10-row loan table |
| `02_sklearn.py` | `DecisionTreeClassifier`, `export_text` and `plot_tree` |
| `03_evaluation.py` | Train/test accuracy against depth; `ccp_alpha` pruning; feature importance |

## Try it yourself

1. Draw the tree for the 10-row loan table on paper first. Then fit `DecisionTreeClassifier` on it and compare.
2. Train a `DecisionTreeRegressor` on `diabetes` and plot its predictions against `bmi`. Why does it look like a staircase?
3. Change `random_state` and refit a deep tree. Do the top splits change? This instability is why we need Day 10.
