"""Day 13 - How many clusters? Elbow, silhouette, and a business profile."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from bootcamp.data import load_customers
from bootcamp.plots import plt, save

df = load_customers()
X = StandardScaler().fit_transform(df[["annual_income_k", "spending_score"]])

ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(ks, inertia, "o-")
axes[0].set_title("Elbow: within-cluster SSE")
axes[0].set_xlabel("k")
axes[1].plot(ks, sil, "o-", color="tab:green")
axes[1].set_title("Silhouette score (higher is better)")
axes[1].set_xlabel("k")
save(fig, __file__, "elbow_and_silhouette")
best_k = list(ks)[sil.index(max(sil))]
print("best k by silhouette:", best_k, "score", round(max(sil), 3))

df["segment"] = KMeans(best_k, n_init=10, random_state=0).fit_predict(X)
profile = df.groupby("segment")[["annual_income_k", "spending_score", "age"]].mean().round(1)
profile["customers"] = df.segment.value_counts().sort_index()
print("\nSegment profile (name each one for the marketing team):")
print(profile.to_string())
