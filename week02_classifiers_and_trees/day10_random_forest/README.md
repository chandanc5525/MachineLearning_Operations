# Day 10: Bagging and random forest, plus checkpoint 2

Handbook: Chapter 10

## Goal

See why averaging many trees beats one tree, use the out-of-bag score as free validation, and measure importance properly with permutation importance.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Bootstrap sampling and voting in NumPy; bagging vs random forest; the 36.8% out-of-bag fact |
| `02_sklearn.py` | `BaggingClassifier`, `RandomForestClassifier`, OOB score, permutation importance |
| `03_evaluation.py` | Checkpoint 2 starter: six classifiers compared with the same stratified folds |

## Checkpoint 2 (60 minutes)

Using `03_evaluation.py` as a starting point:

1. Add your own tuned version of two of the models.
2. Decide which metric matters for this problem and rank the models by it.
3. Write one page defending your pick. Cover the score, its variance across folds, speed, and how easy it is to explain to a doctor.
