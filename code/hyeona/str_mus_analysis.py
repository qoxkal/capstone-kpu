"""STR·MUS가 왜 약한지 보는 분석 두 가지 (ext_val만 읽음, 재학습 없음, GPU 노드의 job 안에서만 실행).

  (1) 색 통계: ext_val 사진 3,587장의 클래스별 평균 색(R,G,B), 채도, 밝기. 모델과 무관하게 한 번만 계산한다.
      STR과 MUS를 색 숫자 5개만으로 가르는 간단한 분류기(로지스틱 회귀, 5겹 교차검증)의 정확도도 같이 낸다.
      → 색만으로도 잘 갈리면 "색이 단서일 수 있다", 거의 못 가르면 "색이 아닌 무늬·구조가 필요하다"는 근거가 된다.
  (2) t-SNE: 학습이 끝난 run의 마지막 체크포인트로 ext_val 사진의 마지막 층 직전 특징(512차원)을 뽑아 2차원으로 줄인다.
      좌표계는 run마다 달라서 다른 run의 그림과 위치를 직접 비교할 수 없다 (같은 그림 안에서 점이 섞였는지만 본다).

출력(--out 폴더, 작은 JSON만): color_stats.json, tsne_<run_id>.json (약 100KB, schema 1 viz 형식 + protocol·seed·rare_class).
특징·logit 원본(npz)은 만들지 않는다. 사용 예는 str_mus_analysis.sbatch.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

import numpy as np  # noqa: E402

COLOR_KEYS = ["R", "G", "B", "채도", "밝기"]
# eval_extval.py·save_run.py를 가져다 쓰지 않고 여기에 둔다: 서버 저장소가 오래돼도(gray.py 없음 등) 돌아가게 하려는 것
PROTOCOL_FILES = {"P2": "configs/protocol_p2.json", "P2-cos": "configs/protocol_p2_cos.json",
                  "P2-cos-sj-light": "configs/protocol_p2_cos_sj_light.json",
                  "P2-cos-sj-strong": "configs/protocol_p2_cos_sj_strong.json",
                  "P2-sj-strong": "configs/protocol_p2_sj_strong.json"}


def tsne_2d(features, seed=0, perplexity=30):
    """code/save_run.py의 tsne_2d와 같다 (특징 N x 512 → PCA 50차원 → t-SNE 2차원)."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    x = np.asarray(features, dtype=np.float32)
    x = PCA(n_components=min(50, x.shape[1]), random_state=seed).fit_transform(x)
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(x)


def color_features(batch_u8):
    """uint8 사진 묶음(N,H,W,3) → 사진마다 [평균 R, G, B, 평균 채도, 평균 밝기] (모두 0~1)."""
    x = np.asarray(batch_u8, dtype=np.float32) / 255.0
    mx, mn = x.max(axis=3), x.min(axis=3)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return np.stack([x[..., 0].mean((1, 2)), x[..., 1].mean((1, 2)), x[..., 2].mean((1, 2)),
                     sat.mean((1, 2)), mx.mean((1, 2))], axis=1)


def color_summary(feats, labels, names, pair=("STR", "MUS"), seed=0):
    """클래스별 색 평균·표준편차와, 두 클래스를 색 숫자만으로 가르는 교차검증 정확도(균형)를 계산한다."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    feats, labels = np.asarray(feats, dtype=np.float64), np.asarray(labels)
    per_class = {}
    for c, n in enumerate(names):
        f = feats[labels == c]
        if len(f):
            per_class[n] = dict(n=int(len(f)), mean=[round(float(v), 4) for v in f.mean(0)],
                                std=[round(float(v), 4) for v in f.std(0)])
    a, b = names.index(pair[0]), names.index(pair[1])
    m = (labels == a) | (labels == b)
    y = (labels[m] == a).astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    acc = cross_val_score(clf, feats[m], y, cv=5, scoring="balanced_accuracy")
    return dict(keys=COLOR_KEYS, per_class=per_class,
                pair=dict(classes=list(pair), n=[int((y == 1).sum()), int((y == 0).sum())],
                          color_only_balanced_acc=round(float(acc.mean()), 4), fold_std=round(float(acc.std()), 4),
                          chance=0.5))


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[], help="run.json glob (비우면 색 통계만)")
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--split", default=os.path.join(REPO, "code", "bomin", "ext_val", "ext_split.json"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--artifacts-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tsne-seed", type=int, default=0)
    return p.parse_args()


def main():
    a = get_args()
    import torch
    from v2.config import load_protocol
    from v2.data import EvalImages, ImageStore, build_cache
    from v2.ids import CLASS_NAMES, rare_class, read_json, sha256_file, sha256_json
    from v2.manifests import V2Manifests
    from v2.metrics import compute_metrics
    from v2.model import build_model
    from v2.train import predict

    m = V2Manifests(a.manifests)
    sp = read_json(a.split)
    if sp["data_version"] != m.data_version or sp["test_eval_hash"] != m.eval_hash("test"):
        raise SystemExit("ext_split.json이 지금 manifest와 다릅니다")
    if sha256_json(sp["ext_val"]) != sp["ext_val_hash"] or set(sp["ext_val"]) & set(sp["ext_test"]):
        raise SystemExit("ext_split.json 손상 또는 val/test 겹침")
    allowed = set(sp["ext_val"])
    ext_ids = [i for i in m.eval_ids("test") if m.by_id[i]["source_index"] in allowed]  # ext_test는 읽지 않는다
    assert len(ext_ids) == len(allowed)
    ev = EvalImages(m, ext_ids)
    arr, _ = build_cache(ImageStore(m, a.pool_root), ev.ids, a.cache_root, m.meta["image_shape"])
    ev.attach(arr)
    os.makedirs(a.out, exist_ok=True)

    feats = np.concatenate([color_features(xb) for xb in ev.batches(256)])
    cs = color_summary(feats, ev.labels, list(CLASS_NAMES))
    with open(os.path.join(a.out, "color_stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(split="ext_val", n=int(len(ev.labels)), **cs), f, ensure_ascii=False, indent=1)
    print(f"[ok] color_stats.json  STR vs MUS 색만으로 균형정확도 {cs['pair']['color_only_balanced_acc']:.3f} (우연 0.5)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in sorted({p for g in a.runs for p in glob.glob(g)}):
        rec = read_json(path)
        if rec.get("schema") != 2 or rec.get("status") not in ("trained", "evaluated"):
            print(f"[skip] {path}: status {rec.get('status')}", flush=True)
            continue
        d = rec["data"]
        if (m.data_version, m.pool_hash, m.val_roles_hash) != (d["data_version"], d["pool_manifest_hash"], d["val_roles_hash"]):
            raise SystemExit(f"{path}: manifest가 학습 때와 다름")
        pid = rec["protocol"]["protocol_id"]
        protocol, phash = load_protocol(os.path.join(REPO, PROTOCOL_FILES[pid]))
        if phash != rec["protocol"]["protocol_hash"]:
            raise SystemExit(f"{path}: protocol 파일이 학습 때와 다름")
        ck_path = os.path.join(a.artifacts_root, rec["run_id"], "last.pt")
        if sha256_file(ck_path) != rec["artifacts"]["private"]["last.pt"]:
            raise SystemExit(f"{ck_path}: 해시가 run.json과 다름")
        model, _ = build_model(dict(protocol, model=dict(protocol["model"], pretrained=None)), rec["seed"])
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["run_uid"] != rec["run_uid"]:
            raise SystemExit(f"{ck_path}: 다른 run의 체크포인트")
        model.load_state_dict(ck["model"])
        model.to(device)
        amp = device.type == "cuda" and protocol["amp"]["cuda"] == "fp16_gradscaler"
        mean = torch.tensor(protocol["input"]["mean"], device=device).view(1, 3, 1, 1)
        std = torch.tensor(protocol["input"]["std"], device=device).view(1, 3, 1, 1)
        z, f = predict(model, ev, mean, std, device, amp, int(protocol["eval_batch_size"]), with_features=True)
        met = compute_metrics(z, ev.labels, sample_ids=ev.ids)
        xy = tsne_2d(f, seed=a.tsne_seed)
        out = dict(schema=1, owner=rec.get("owner"), run_id=rec["run_id"], method=rec["method"], cond=rec["cond"],
                   protocol=pid, seed=rec["seed"], rare_class=CLASS_NAMES[rare_class(rec["cond"])], split="ext_val",
                   confusion=met["confusion"],
                   xy=[[round(float(u), 1), round(float(v), 1)] for u, v in xy],
                   y=[int(v) for v in ev.labels], p=[int(v) for v in z.argmax(1)])
        with open(os.path.join(a.out, f"tsne_{rec['run_id']}.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh)
        print(f"[ok] tsne_{rec['run_id']}.json", flush=True)


if __name__ == "__main__":
    main()
