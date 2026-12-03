# Day 1: How machine learning works

Handbook: Chapter 1

## Goal

By the end of the session you should be able to explain the difference between training error and test error, and say why a model that is perfect on training data can still fail.

## Files

| File | What it shows |
| --- | --- |
| `01_numpy_pandas_warmup.py` | Arrays, dot products, broadcasting, and a first look at the `diabetes` table |
| `02_train_test_split.py` | A deep tree memorises the training data and does worse on new data |
| `03_under_overfitting.py` | Polynomial degree 1, 4 and 15 on the same points; train and test error by degree |

Run from the repo root:

```bash
python week01_ml_foundations/day01_how_ml_works/01_numpy_pandas_warmup.py
python week01_ml_foundations/day01_how_ml_works/02_train_test_split.py
python week01_ml_foundations/day01_how_ml_works/03_under_overfitting.py
```

Figures are saved in `outputs/`.

## Try it yourself

1. In `03_under_overfitting.py`, change the training set from 20 points to 200. What happens to the degree-15 curve, and why?
2. Raise the noise from 0.25 to 0.6. Which degree is now best?
3. In `02_train_test_split.py`, try `max_depth` from 1 to 10 and note the depth with the lowest test MSE.
