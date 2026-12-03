"""Day 7 - Multinomial Naive Bayes spam filter from scratch.

Score each class with  log P(class) + sum over words of log P(word | class),
using Laplace (+1) smoothing so an unseen word does not zero everything out.
"""
import re
from collections import Counter

import numpy as np

from bootcamp.data import load_sms


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


class NaiveBayesText:
    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        self.vocab = sorted({w for t in texts for w in tokenize(t)})
        self.log_prior, self.log_like = {}, {}
        for c in self.classes:
            docs = [t for t, l in zip(texts, labels) if l == c]
            self.log_prior[c] = np.log(len(docs) / len(texts))
            counts = Counter(w for t in docs for w in tokenize(t))
            total = sum(counts.values())
            # Laplace smoothing: +1 to every word count, +|V| to the total
            self.log_like[c] = {w: np.log((counts[w] + 1) / (total + len(self.vocab))) for w in self.vocab}
            self.log_like[c]["<unk>"] = np.log(1 / (total + len(self.vocab)))
        return self

    def scores(self, text):
        out = {}
        for c in self.classes:
            ll = self.log_like[c]
            out[c] = self.log_prior[c] + sum(ll.get(w, ll["<unk>"]) for w in tokenize(text))
        return out

    def predict(self, texts):
        return [max(self.scores(t), key=self.scores(t).get) for t in texts]


df = load_sms()
train, test = df.iloc[:33], df.iloc[33:]
nb = NaiveBayesText().fit(train.text.tolist(), train.label.tolist())
pred = nb.predict(test.text.tolist())
print("test accuracy:", round(np.mean(np.array(pred) == test.label.values), 3))

for msg in ["Claim your free prize now, call today", "Can we move the review call to Friday"]:
    s = nb.scores(msg)
    verdict = "SPAM" if s[1] > s[0] else "ham"
    print(f"{verdict:<5} log-scores ham={s[0]:.1f} spam={s[1]:.1f}  <- {msg!r}")
