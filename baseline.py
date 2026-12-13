"""
baseline.py: the classical baseline from the proposal.

A TF-IDF + logistic regression classifier is trained on the ORIGINAL ISOT articles,
then tested on the same held-out articles in three versions (original, no_cues, no_style). 
If it leans on source cues, its accuracy and macro F1 will drop on the cue-removed versions. 
That drop is the main result to compare against the verifier.
"""
import json
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from isot import get_splits

train, test = get_splits()

# Word and word-pair features. min_df drops very rare terms; sublinear_tf dampens long articles.
v = TfidfVectorizer(max_features=100000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
X_train = v.fit_transform(train["original"])
clf = LogisticRegression(max_iter=1000).fit(X_train, train["label"])

results = {}
for version in ["original", "no_cues", "no_style"]:
    pred = clf.predict(v.transform(test[version]))
    results[version] = {
        "accuracy": accuracy_score(test["label"], pred),
        "macro_f1": f1_score(test["label"], pred, average="macro"),
    }
    print(f"{version:9s} accuracy={results[version]['accuracy']:.4f} macro_f1={results[version]['macro_f1']:.4f}")

# The drop relative to the original text is the number the proposal compares across models.
for version in ["no_cues", "no_style"]:
    drop = results["original"]["accuracy"] - results[version]["accuracy"]
    print(f"accuracy drop, original -> {version}: {drop:.4f}")

os.makedirs("results", exist_ok=True)
with open("results/baseline.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved results/baseline.json")


# The classifier rely on Positive weight = pushes toward FAKE, negative = toward REAL.
import numpy as np
names = np.array(v.get_feature_names_out())
order = np.argsort(clf.coef_[0])
real_feats, fake_feats = list(names[order[:25]]), list(names[order[::-1][:25]])
print("Most REAL-indicating features:", real_feats)
print("Most FAKE-indicating features:", fake_feats)
with open("results/baseline_features.txt", "w", encoding="utf-8") as f:
    f.write("REAL: " + ", ".join(real_feats) + "\nFAKE: " + ", ".join(fake_feats) + "\n")