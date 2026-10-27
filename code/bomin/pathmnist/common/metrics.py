import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, y_pred, probs, num_classes, full=False):
    """full=True면 test용 추가 지표(클래스별 AP, 정규화 confusion matrix)까지 계산."""
    labels = list(range(num_classes))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    try:
        auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        auroc = float("nan")
    out = {
        "macro_f1": float(np.mean(f1)),          # 주 지표 / best checkpoint 선택 기준
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(np.mean(rec)),          # = macro recall
        "macro_auroc": auroc,
        "f1_per_class": [float(v) for v in f1],
        "recall_per_class": [float(v) for v in rec],
        "precision_per_class": [float(v) for v in prec],
    }
    if full:
        onehot = np.eye(num_classes)[y_true]
        out["ap_per_class"] = [float(average_precision_score(onehot[:, c], probs[:, c])) for c in labels]
        out["confusion_norm"] = confusion_matrix(y_true, y_pred, labels=labels, normalize="true").round(4).tolist()
    return out
