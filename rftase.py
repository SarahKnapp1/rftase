"""
RFTASE: random forest on AF3 embeddings, classifying CXXX' sequences as
multiple-turnover (MTO) or non-MTO (STO + NON).

Runs the cross-validation, then scores the test set and the remaining CXXX'
sequences with the model left by the final fold, which is the model reported
in the paper. The scan is then repeated with a model refitted on all 329
training peptides, and the two sets of scores are compared.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report

TRAIN = "data/train_validation_mean_embeddings_labeled.csv"
TEST = "data/test_mean_embeddings_labeled.csv"
SCAN = "data/ND_mean_embeddings.csv"
CANDIDATES = "data/reported_candidates.txt"
THRESHOLD = 0.65

HP = dict(n_estimators=300, max_depth=5, min_samples_leaf=10,
          random_state=42, class_weight="balanced")


def load(path, labelled=True):
    df = pd.read_csv(path)
    if labelled:
        known = df["Exp_Result"].isin(["MTO", "STO", "NON"])
        if not known.all():
            print(f"{path}: dropped {(~known).sum()} rows without a class")
            df = df[known]
    X = df.drop(columns=[c for c in ("peptide", "Exp_Result") if c in df], errors="ignore").values
    y = np.where(df["Exp_Result"].isin(["NON", "STO"]), "NON-STO", "MTO") if labelled else None
    return df, X, y


def mto_prob(model, scaler, X):
    return model.predict_proba(scaler.transform(X))[:, list(model.classes_).index("MTO")]


# ---- training data ----
train_df, X, y = load(TRAIN)
print(f"training: {len(y)} peptides, {(y == 'MTO').sum()} MTO, {(y != 'MTO').sum()} non-MTO\n")

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)

# ---- cross-validation ----
true_all, pred_all, prob_all = [], [], []
for train_idx, val_idx in skf.split(X, y):
    sc = StandardScaler()
    m = RandomForestClassifier(**HP).fit(sc.fit_transform(X[train_idx]), y[train_idx])
    p = mto_prob(m, sc, X[val_idx])
    true_all += list(y[val_idx])
    pred_all += list(np.where(p >= 0.5, "MTO", "NON-STO"))
    prob_all += list(p)

true_all, pred_all, prob_all = map(np.array, (true_all, pred_all, prob_all))
print("cross-validation")
print(f"  accuracy          {accuracy_score(true_all, pred_all):.3f}")
print(f"  balanced accuracy {balanced_accuracy_score(true_all, pred_all):.3f}")
print(f"  ROC AUC           {roc_auc_score(true_all == 'MTO', prob_all):.3f}")
print(classification_report(true_all, pred_all, digits=3))

# ---- the two models ----
# the loop above leaves m and sc holding the final fold; rebuild them explicitly
for train_idx, _ in skf.split(X, y):
    sc_fold = StandardScaler()
    m_fold = RandomForestClassifier(**HP).fit(sc_fold.fit_transform(X[train_idx]), y[train_idx])
print(f"fold model trained on {len(train_idx)} of {len(y)} peptides")

sc_full = StandardScaler().fit(X)
m_full = RandomForestClassifier(**HP).fit(sc_full.transform(X), y)
print(f"refit model trained on all {len(y)}\n")

# ---- test set ----
test_df, X_test, y_test = load(TEST)
p_test = mto_prob(m_fold, sc_fold, X_test)
pred_test = np.where(p_test >= 0.5, "MTO", "NON-STO")
print(f"test set: {len(y_test)} peptides, accuracy {accuracy_score(y_test, pred_test):.3f}, "
      f"AUC {roc_auc_score(y_test == 'MTO', p_test):.3f}")
print(pd.DataFrame(confusion_matrix(y_test, pred_test, labels=["MTO", "NON-STO"]),
                   index=["MTO", "NON-STO"], columns=["MTO", "NON-STO"]).to_string(), "\n")

# ---- scan, and fold model vs refit ----
scan_df, X_scan, _ = load(SCAN, labelled=False)
p_fold = mto_prob(m_fold, sc_fold, X_scan)
p_full = mto_prob(m_full, sc_full, X_scan)

rho, _ = spearmanr(p_fold, p_full)
print(f"scan: {len(p_fold)} sequences, Spearman rho between the two models = {rho:.3f}")
print(f"passing {THRESHOLD}: fold {(p_fold >= THRESHOLD).sum()}, "
      f"refit {(p_full >= THRESHOLD).sum()}, "
      f"both {((p_fold >= THRESHOLD) & (p_full >= THRESHOLD)).sum()}")

out = pd.DataFrame({"peptide": scan_df["peptide"].str.lower(),
                    "fold": p_fold, "refit": p_full})
out.sort_values("fold", ascending=False).to_csv("data/scan_scored.csv", index=False)

# ---- the candidates reported in the paper ----
wanted = [w.lower() for line in open(CANDIDATES)
          if not line.lstrip().startswith("#") for w in line.split()]
sel = out[out["peptide"].isin(wanted)]
print(f"\nreported candidates ({len(sel)} of {len(wanted)} found)")
print(sel.sort_values("fold", ascending=False).to_string(
    index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\npassing {THRESHOLD}: fold {(sel['fold'] >= THRESHOLD).sum()}/{len(sel)}, "
      f"refit {(sel['refit'] >= THRESHOLD).sum()}/{len(sel)}")
