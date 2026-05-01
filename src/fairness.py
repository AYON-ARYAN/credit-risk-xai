# src/fairness.py
import pandas as pd
from sklearn.metrics import roc_auc_score

def group_auc(df, y_true_col='default', y_proba_col='pred_proba', group_col='gender'):
    groups = df[group_col].unique()
    results = {}
    for g in groups:
        sub = df[df[group_col]==g]
        if len(sub[y_true_col].unique())>1:
            results[g] = roc_auc_score(sub[y_true_col], sub[y_proba_col])
        else:
            results[g] = None
    return results

# Example workflow: after running model predict_proba, add proba column to test set and call group_auc.
