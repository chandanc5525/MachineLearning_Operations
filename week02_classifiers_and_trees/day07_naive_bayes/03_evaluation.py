"""Day 7 - Which mistake costs more?

For a spam filter, a real message sent to the spam folder (false positive)
usually hurts more than one spam reaching the inbox. So we watch precision.
"""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from bootcamp.data import load_sms
from bootcamp.plots import plt, save

sms = load_sms()
model = make_pipeline(CountVectorizer(), MultinomialNB())
proba = cross_val_predict(model, sms.text, sms.label, cv=5, method="predict_proba")[:, 1]

thresholds = np.linspace(0.1, 0.95, 18)
prec = [precision_score(sms.label, proba >= t, zero_division=1) for t in thresholds]
rec = [recall_score(sms.label, proba >= t) for t in thresholds]

fig, ax = plt.subplots()
ax.plot(thresholds, prec, "o-", label="precision (no real mail lost)")
ax.plot(thresholds, rec, "o-", label="recall (spam caught)")
ax.set_xlabel("spam threshold")
ax.set_title("Raising the threshold protects real messages")
ax.legend()
save(fig, __file__, "spam_threshold")
for t, p, r in zip(thresholds[::4], prec[::4], rec[::4]):
    print(f"threshold {t:.2f}: precision {p:.2f}, recall {r:.2f}")
