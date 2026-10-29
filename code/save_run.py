"""팀 공통 결과 저장. 학습이 끝난 뒤(검증 최고 체크포인트 기준 점수로) save_run()을 한 번 부르면 된다.

지표는 이 파일이 점수(logit)에서 직접 계산한다. 그래서 누가 돌려도 같은 정의로 계산된다.
저장 위치: <root>/<owner>/<method>/<run_id>/run.json, logits.npz  (owner: hyeona, cheolmin, bomin)

사용 예 (학습 코드 맨 끝):
    from save_run import save_run
    save_run(root="results", owner="hyeona", method="ce", cond="tum_0100", seed=11,
             config=dict(opt="adamw", lr=3e-4, wd=1e-4, sched="cosine_warmup", aug="flip_rot",
                         batch_size=64, epochs=30, ckpt_rule="best_val_macro_f1",
                         loss_params={}, code="train_path_v6.py"),
             test_logits=te_logits, test_labels=te_y, val_logits=va_logits, val_labels=va_y,
             variant="",  # 같은 방법을 다른 설정으로 돌릴 때 구분용(예: "b0.999")
             features=te_feat)  # 선택: 테스트 이미지의 마지막 층 직전 특징(N x 512). 주면 대시보드에 t-SNE 그림이 생김

baseline v2 (schema 2): code/v2/train.py가 학습 레코드를 저장하고(status=trained), test 지표는 code/v2/evaluate.py만
추가한다. 직접 부를 때는 save_run(root, schema=2, record=rec). 형식은 docs/RESULT_SCHEMA_V2.md.
"""
import json, os, subprocess, sys, time
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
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
        confusion=confusion_matrix(labels, pred, labels=list(range(num_classes))).tolist(),  # 행=실제, 열=예측(개수)
        n_test=int(len(labels)), n_tum_test=int((labels == tum).sum()),
    )


def tsne_2d(features, seed=0, perplexity=30):
    """특징(N x 512)을 2차원 좌표로 줄인다. 계산이 무거우니 GPU 노드의 job 안에서 학습 직후 한 번만 부른다.
    좌표계는 실행마다 달라서 서로 다른 run의 그림끼리 위치를 직접 비교할 수는 없다."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    x = np.asarray(features, dtype=np.float32)
    x = PCA(n_components=min(50, x.shape[1]), random_state=seed).fit_transform(x)
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(x)


def viz_record(owner, run_id, method, cond, test_logits, test_labels, features=None, seed=0):
    """대시보드의 혼동행렬 표와 t-SNE 그림에 쓰는 작은 파일 내용(약 100KB). features가 없으면 혼동행렬만."""
    m = compute_metrics(test_logits, test_labels)
    rec = dict(schema=1, owner=owner, run_id=run_id, method=method, cond=cond, confusion=m["confusion"])
    if features is not None:
        xy = tsne_2d(features, seed=seed)
        rec.update(xy=[[round(float(a), 1), round(float(b), 1)] for a, b in xy],
                   y=[int(v) for v in np.asarray(test_labels).ravel()],
                   p=[int(v) for v in np.asarray(test_logits).argmax(1)])
    return rec


def save_run(root, owner=None, method=None, cond=None, seed=None, config=None, test_logits=None, test_labels=None,
             val_logits=None, val_labels=None, extra=None, variant="", features=None, *, schema=1, record=None,
             resume=False):
    """schema=1(기본): 기존 동작 그대로. schema=2: v2 학습 레코드(record, status=trained)를 v2.results로 저장한다.
    schema 2에서는 epochs가 필요 없고(update 예산), test 지표를 여기서 넣을 수 없다 (test는 code/v2/evaluate.py만)."""
    if schema == 2:
        if record is None:
            raise ValueError("schema=2 needs record= (code/v2/train.py가 만드는 레코드)")
        if any(x is not None for x in (test_logits, test_labels, val_logits, val_labels, features)):
            raise ValueError("schema=2 does not accept logits here; test metrics come only from code/v2/evaluate.py")
        if record.get("assessments"):
            raise ValueError("schema=2 records are saved as 'trained' without assessments")
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        from v2.results import write_run  # 지연 import: schema 1 사용자는 v2가 필요 없다
        return os.path.dirname(write_run(root, record, resume=resume))
    if schema != 1:
        raise ValueError(f"unknown schema {schema!r}")
    if any(x is None for x in (owner, method, cond, seed, config, test_logits, test_labels)):
        raise TypeError("schema 1 save_run needs owner, method, cond, seed, config, test_logits, test_labels")
    missing = [k for k in REQUIRED if k not in config]
    if missing:
        raise ValueError(f"config에 필요한 항목이 없음: {missing}")
    run_id = f"{method}_{cond}_s{seed}" + (f"_{variant}" if variant else "")  # 같은 방법의 다른 설정(예: b0.999)은 variant로 구분
    d = os.path.join(root, owner, method, run_id)
    os.makedirs(d, exist_ok=True)
    rec = dict(schema=1, run_id=run_id, owner=owner, method=method, cond=cond, seed=int(seed),
               config=config, metrics=compute_metrics(test_logits, test_labels),
               git_commit=_git_commit(), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    if val_logits is not None and val_labels is not None:
        rec["val_metrics"] = compute_metrics(val_logits, val_labels)
    if extra:
        rec["extra"] = extra
    with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    with open(os.path.join(d, "viz.json"), "w", encoding="utf-8") as f:  # 혼동행렬(+ features를 주면 t-SNE 좌표)
        json.dump(viz_record(owner, run_id, method, cond, test_logits, test_labels, features, seed), f, separators=(",", ":"))
    arrays = dict(test_logits=np.asarray(test_logits, dtype=np.float32),
                  test_labels=np.asarray(test_labels).astype(np.int16))
    if val_logits is not None and val_labels is not None:
        arrays.update(val_logits=np.asarray(val_logits, dtype=np.float32),
                      val_labels=np.asarray(val_labels).astype(np.int16))
    np.savez_compressed(os.path.join(d, "logits.npz"), **arrays)
    return d
