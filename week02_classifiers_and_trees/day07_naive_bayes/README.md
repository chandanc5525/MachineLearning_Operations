# Day 7: Naive Bayes

Handbook: Chapter 7

## Goal

Turn Bayes' theorem into a classifier, see why the "naive" independence assumption still works well for text, and pick a threshold based on which error costs more.

## Files

| File | What it shows |
| --- | --- |
| `01_from_scratch.py` | Multinomial Naive Bayes with Laplace smoothing on a 45-message SMS set (`bootcamp.data.load_sms`) |
| `02_sklearn.py` | `GaussianNB` on `iris`; `CountVectorizer` + `MultinomialNB`; most spam-like words |
| `03_evaluation.py` | Precision and recall against the spam threshold |

## Try it yourself

1. Write 10 messages of your own (5 spam, 5 normal) and test the filter. Which ones fool it?
2. Set `alpha=0.01` and `alpha=5` in `MultinomialNB`. What does smoothing do with small data?
3. Swap `CountVectorizer` for `TfidfVectorizer`. Does accuracy change?
