import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

def compute_all_metrics(y_true, y_prob, threshold=0.5):
    """
    Unified evaluation function for ALL experiments:
    pooling / head / species-aware
    """

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    # binary prediction
    y_pred = (y_prob >= threshold).astype(int)

    # ---- ranking metrics ----
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = 0.0

    try:
        auprc = average_precision_score(y_true, y_prob)
    except:
        auprc = 0.0

    # ---- classification metrics ----
    mcc = matthews_corrcoef(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred)

    # specificity
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp + 1e-8)

    return {
        "test_auc": float(auc),
        "test_auprc": float(auprc),
        "test_mcc": float(mcc),
        "test_f1": float(f1),
        "test_acc": float(acc),
        "test_precision": float(prec),
        "test_recall": float(rec),
        "test_specificity": float(specificity),
    }