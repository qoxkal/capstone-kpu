"""팀 공통 결과 저장. 학습이 끝난 뒤(검증 최고 체크포인트 기준 점수로) save_run()을 한 번 부르면 된다.

지표는 이 파일이 점수(logit)에서 직접 계산한다. 그래서 누가 돌려도 같은 정의로 계산된다.
저장 위치: <root>/<method>/<run_id>/run.json, logits.npz

사용 예 (학습 코드 맨 끝):
    from save_run import save_run
    save_run(root="results", method="ce", cond="tum_0100", seed=11,
             config=dict(opt="adamw", lr=3e-4, wd=1e-4, sched="cosine_warmup", aug="flip_rot",
                         batch_size=64, epochs=30, ckpt_rule="best_val_macro_f1",
                         loss_params={}, code="train_path_v6.py"),
             test_logits=te_logits, test_labels=te_y, val_logits=va_logits, val_labels=va_y)
"""
import json, os, subprocess, time
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_fscore_support)

TUM = 8
NUM_CLASSES = 9
REQUIRED = ["opt", "lr", "wd", "sched", "aug", "batch_size", "epochs", "ckpt_rule"]


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def compute_metrics(logits, labels, tum=TUM, num_classes=NUM_CLASSES):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels).astype(int).ravel()
    pred = logits.argmax(1)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, pred, labels=list(range(num_classes)), zero_division=0)
    ap = average_precision_score(labels == tum, _softmax(logits)[:, tum])
    return dict(
        acc=float((pred == labels).mean()),
        macro_f1=float(f1_score(labels, pred, labels=list(range(num_classes)), average="macro", zero_division=0)),
        tum_recall=float(rec[tum]), tum_precision=float(prec[tum]), tum_f1=float(f1[tum]),
        tum_ap=float(ap),
        per_class_recall=[float(x) for x in rec],
        n_test=int(len(labels)), n_tum_test=int((labels == tum).sum()),
    )


def save_run(root, method, cond, seed, config, test_logits, test_labels,
             val_logits=None, val_labels=None, extra=None):
    missing = [k for k in REQUIRED if k not in config]
    if missing:
        raise ValueError(f"config에 필요한 항목이 없음: {missing}")
    run_id = f"{method}_{cond}_s{seed}"
    d = os.path.join(root, method, run_id)
    os.makedirs(d, exist_ok=True)
    rec = dict(schema=1, run_id=run_id, method=method, cond=cond, seed=int(seed),
               config=config, metrics=compute_metrics(test_logits, test_labels),
               git_commit=_git_commit(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    if val_logits is not None and val_labels is not None:
        rec["val_metrics"] = compute_metrics(val_logits, val_labels)
    if extra:
        rec["extra"] = extra
    with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    arrays = dict(test_logits=np.asarray(test_logits, dtype=np.float32),
                  test_labels=np.asarray(test_labels).astype(np.int16))
    if val_logits is not None and val_labels is not None:
        arrays.update(val_logits=np.asarray(val_logits, dtype=np.float32),
                      val_labels=np.asarray(val_labels).astype(np.int16))
    np.savez_compressed(os.path.join(d, "logits.npz"), **arrays)
    return d
