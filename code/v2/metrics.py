"""순수 지표 계산: logits(N x 9) + labels(N) -> 지표 dict. (NumPy만 사용, 저장·학습 모듈을 import하지 않음)

정의는 docs/RESULT_SCHEMA_V2.md의 표와 같다. 값은 모두 0~1 비율(보고서에서만 %p로 변환)이며
NLL은 0 이상, Brier는 0~2다. 정의할 수 없는 값은 None과 이유(`undefined`)로 남기고 NaN을 쓰지 않는다.
"""
import numpy as np

from v2.ids import NORM, NUM_CLASSES, TUM, sha256_json

ECE_BINS = 15


def _check(logits, labels, num_classes=NUM_CLASSES):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels).reshape(-1)
    if z.ndim != 2 or z.shape[1] != num_classes:
        raise ValueError(f"logits must be N x {num_classes}, got {z.shape}")
    if len(y) != z.shape[0] or len(y) == 0:
        raise ValueError(f"labels length {len(y)} != logits rows {z.shape[0]} (or empty)")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits contain NaN/Inf")
    if not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.equal(np.mod(y, 1), 0)):
            raise ValueError("labels must be integers")
    y = y.astype(np.int64)
    if y.min() < 0 or y.max() >= num_classes:
        raise ValueError("labels out of class range")
    return z, y


def log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    s = z - m
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


def confusion(y, pred, num_classes=NUM_CLASSES):
    c = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(c, (y, pred), 1)
    return c


def prf_from_confusion(c):
    """zero_division=0: 분모가 0이면 0. F1 = 2TP / (2TP + FP + FN)."""
    tp = np.diag(c).astype(np.float64)
    col = c.sum(axis=0).astype(np.float64)
    row = c.sum(axis=1).astype(np.float64)
    prec = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    rec = np.divide(tp, row, out=np.zeros_like(tp), where=row > 0)
    den = 2 * tp + (col - tp) + (row - tp)
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return prec, rec, f1


def macro_f1(labels, pred, num_classes=NUM_CLASSES):
    y = np.asarray(labels).astype(np.int64).reshape(-1)
    p = np.asarray(pred).astype(np.int64).reshape(-1)
    _, _, f1 = prf_from_confusion(confusion(y, p, num_classes))
    return float(f1.mean())


def per_class_f1(labels, pred, num_classes=NUM_CLASSES):
    y = np.asarray(labels).astype(np.int64).reshape(-1)
    p = np.asarray(pred).astype(np.int64).reshape(-1)
    return prf_from_confusion(confusion(y, p, num_classes))[2]


def average_precision(positive, score):
    """양성=positive(bool)에 대한 AP = sum_k (R_k - R_{k-1}) P_k (임계값 = 서로 다른 점수, 동점은 한 번에 처리)."""
    pos = np.asarray(positive, dtype=bool)
    s = np.asarray(score, dtype=np.float64)
    n_pos = int(pos.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    s, pos = s[order], pos[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    tps = np.cumsum(pos)[idx].astype(np.float64)
    fps = (idx + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev) * precision))


def ece_top_label(probs, y, bins=ECE_BINS):
    """top-label confidence, 같은 폭 15구간 [0,1/15], (1/15,2/15], ..., (14/15,1]."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    b = np.searchsorted(edges[1:], conf, side="left")
    b = np.clip(b, 0, bins - 1)
    n = len(y)
    total = 0.0
    for i in range(bins):
        m = b == i
        k = int(m.sum())
        if k:
            total += (k / n) * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def compute_metrics(logits, labels, sample_ids=None, require_all_classes=True, num_classes=NUM_CLASSES):
    """logits는 '유효 logit'(cosine head면 s*cos)이어야 한다. 보정 결과도 같은 함수로 계산한다."""
    z, y = _check(logits, labels, num_classes)
    if sample_ids is not None:
        if len(sample_ids) != len(y):
            raise ValueError("sample_ids length mismatch")
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError("duplicate sample_ids")
    present = np.bincount(y, minlength=num_classes) > 0
    if require_all_classes and not present.all():
        missing = [int(i) for i in np.where(~present)[0]]
        raise ValueError(f"evaluation set must contain every class; missing {missing}")
    lp = log_softmax(z)
    p = np.exp(lp)
    pred = z.argmax(axis=1)
    c = confusion(y, pred, num_classes)
    prec, rec, f1 = prf_from_confusion(c)
    undefined = {}
    bal = float(rec.mean()) if present.all() else None
    if bal is None:
        undefined["balanced_acc"] = "class_absent"
    ap = average_precision(y == TUM, p[:, TUM])
    if ap is None:
        undefined["tum_ap"] = "no_positive"
    onehot = np.eye(num_classes)[y]
    out = dict(
        n=int(len(y)), n_tum=int((y == TUM).sum()),
        acc=float((pred == y).mean()),
        macro_f1=float(f1.mean()),
        non_tum_macro_f1=float(f1[:TUM].mean()),
        balanced_acc=bal,
        tum_recall=float(rec[TUM]), tum_precision=float(prec[TUM]), tum_f1=float(f1[TUM]),
        tum_ap=ap,
        nll=float(-lp[np.arange(len(y)), y].mean()),
        brier=float(((p - onehot) ** 2).sum(axis=1).mean()),
        ece15=ece_top_label(p, y),
        per_class_precision=[float(v) for v in prec],
        per_class_recall=[float(v) for v in rec],
        per_class_f1=[float(v) for v in f1],
        confusion=c.tolist(),
        errors=dict(nontum_to_tum=int(c[:TUM, TUM].sum()), norm_to_tum=int(c[NORM, TUM]),
                    tum_to_norm=int(c[TUM, NORM])),
    )
    if sample_ids is not None:
        out["sample_order_hash"] = sha256_json(list(sample_ids))
    if undefined:
        out["undefined"] = undefined
    return out
