"""Day 7 - GaussianNB for numbers, MultinomialNB for word counts."""
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import make_pipeline

from bootcamp.data import load_sms

X, y = load_iris(return_X_y=True)
print("GaussianNB on iris, 5-fold accuracy:", round(cross_val_score(GaussianNB(), X, y, cv=5).mean(), 3))

sms = load_sms()
spam_filter = make_pipeline(CountVectorizer(lowercase=True), MultinomialNB(alpha=1.0))
print("MultinomialNB on SMS, 5-fold accuracy:",
      round(cross_val_score(spam_filter, sms.text, sms.label, cv=5).mean(), 3))

spam_filter.fit(sms.text, sms.label)
vec, nb = spam_filter[0], spam_filter[1]
words = vec.get_feature_names_out()
spamminess = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
top = spamminess.argsort()[::-1][:10]
print("most spam-indicating words:", [words[i] for i in top])
