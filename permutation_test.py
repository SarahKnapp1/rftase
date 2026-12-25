"""
Permutation test for the RFTASE classifier.

The whole cross-validation is repeated with the class labels randomly
permuted, so that no real relationship between the embeddings and the labels
remains. If the pipeline is sound, performance on permuted labels should fall
to chance. This checks that the reported performance does not follow from the
size of the feature set alone (384 features for 329 peptides).

Takes about ten minutes. Not needed to reproduce the figures.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

TRAIN = "data/train_validation_mean_embeddings_labeled.csv"

# With 100 permutations the smallest reachable P is 1/101, reported as < 0.01.
N_PERMUTATIONS = 100
SEED = 0                  # seed for the permutations, so the run repeats exactly

# The same hyperparameters as in rftase.py. Nothing about the model changes
# here; only the labels do.
HP = dict(
    n_estimators=300,         # number of trees in the forest
    max_depth=5,              # trees are limited to depth 5, to limit overfitting
    min_samples_leaf=10,      # every leaf must hold at least 10 training peptides
    random_state=42,          # fixed seed, so every run gives the same result
    class_weight="balanced",
)


def cross_validate(X, labels):
    """Ten-fold cross-validation; returns balanced accuracy and ROC AUC."""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
    true, pred, prob = [], [], []
    for train_idx, val_idx in skf.split(X, labels):
        sc = StandardScaler()
        m = RandomForestClassifier(**HP).fit(sc.fit_transform(X[train_idx]), labels[train_idx])
        p = m.predict_proba(sc.transform(X[val_idx]))[:, list(m.classes_).index("MTO")]
        true += list(labels[val_idx]); prob += list(p)
        pred += list(np.where(p >= 0.5, "MTO", "NON-STO"))
    true, pred, prob = map(np.array, (true, pred, prob))
    return balanced_accuracy_score(true, pred), roc_auc_score(true == "MTO", prob)


# ---- the real labels ----
df = pd.read_csv(TRAIN)
X = df.drop(columns=["peptide", "Exp_Result"]).values
y = np.where(df["Exp_Result"].isin(["NON", "STO"]), "NON-STO", "MTO")

real_bal, real_auc = cross_validate(X, y)
print(f"true labels:  balanced accuracy {real_bal:.3f}   AUC {real_auc:.3f}")
print(f"running {N_PERMUTATIONS} permutations, this takes about ten minutes\n")

# ---- the permuted labels ----
# Each round shuffles the labels and repeats the whole cross-validation, so
# the scaler and the forest are refitted from scratch every time.
rng = np.random.default_rng(SEED)
null_bal, null_auc = [], []
for i in range(N_PERMUTATIONS):
    b, a = cross_validate(X, rng.permutation(y))
    null_bal.append(b); null_auc.append(a)
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{N_PERMUTATIONS}")

null_bal, null_auc = np.array(null_bal), np.array(null_auc)

# Keep the whole null distribution, so it can be plotted without running again.
pd.DataFrame({"balanced_accuracy": null_bal, "auc": null_auc}).to_csv(
    "data/permutation_null.csv", index=False)

# ---- the result ----
# A null centred on 0.5 means the pipeline finds nothing when there is nothing
# to find, which is what it should do.
n = N_PERMUTATIONS
print(f"\npermuted labels, {n} permutations")
print(f"  balanced accuracy {null_bal.mean():.3f} +/- {null_bal.std():.3f}"
      f"   (range {null_bal.min():.3f} to {null_bal.max():.3f})")
print(f"  AUC               {null_auc.mean():.3f} +/- {null_auc.std():.3f}"
      f"   (range {null_auc.min():.3f} to {null_auc.max():.3f})")
print(f"\n  permutations reaching the true balanced accuracy: {(null_bal >= real_bal).sum()} of {n}")
print(f"  permutations reaching the true AUC:               {(null_auc >= real_auc).sum()} of {n}")

# P is (1 + how many permutations reached the true value) / (1 + how many were run).
print(f"\n  P (balanced accuracy) = {(1 + (null_bal >= real_bal).sum()) / (n + 1):.4f}")
print(f"  P (AUC)               = {(1 + (null_auc >= real_auc).sum()) / (n + 1):.4f}")
