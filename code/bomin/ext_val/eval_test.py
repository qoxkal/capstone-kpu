"""희소 클래스 돌리기 최종 test 평가 (한 번만). 재학습 없음.

선택 잠금 파일(reports/bomin/rare_rotation/final_selection_lock.json)이 git에 커밋된 상태 그대로 있을 때만 실행된다.
마지막 체크포인트(last.pt)를 두 test에서 잰다.
  - ext_test  : 공식 test 중 ext_val에 쓰지 않은 나머지 절반 (ext_split.json의 ext_test, 지금까지 열지 않음)
  - test_full : 공식 test 전체 (CRC-VAL-HE-7K, 7,180장)
결과는 run.json을 고치지 않고 --out 폴더에 run별 JSON(지표만)과 logits/<run_id>.npz(서버에만 둠)로 쓴다.
같은 --out 폴더에서 이미 연 run은 다시 열지 않는다 (OPENED/<run_id> 표시).
희소 클래스 돌리기 조건(*_0050, r101)만 받는다. GPU 노드의 job 안에서만 실행 (master 금지). 사용 예는 extval.sbatch 참고:
  python code/bomin/ext_val/eval_test.py --runs 'results/bomin/*/*_0050_s*_r101_A_P2-cos*/run.json' \
      --pool-root ... --cache-root ... --artifacts-root ... --out /data/$USER/final_test
"""
import argparse
import csv
import datetime
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from v2.config import load_protocol  # noqa: E402
from v2.data import EvalImages, ImageStore, build_cache  # noqa: E402
from v2.ids import CLASS_NAMES, rare_class, read_json, sha256_file, sha256_json  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402
from v2.metrics import compute_metrics  # noqa: E402
from v2.model import build_model  # noqa: E402
from v2.train import predict  # noqa: E402

LOCK = os.path.join(REPO, "reports", "bomin", "rare_rotation", "final_selection_lock.json")
PROTOCOL_FILES = {"P2-cos": "configs/protocol_p2_cos.json", "P2-cos-sj-strong": "configs/protocol_p2_cos_sj_strong.json"}
KEYS = ["rare_recall", "rare_f1", "rare_precision", "non_rare_macro_f1", "non_rare_recall",
        "tum_recall", "tum_f1", "macro_f1", "balanced_acc", "acc"]


def check_lock():
    """잠금 파일이 git에 커밋돼 있고 고쳐지지 않았는지 확인한다. 아니면 멈춘다."""
    rel = os.path.relpath(LOCK, REPO)
    if not os.path.exists(LOCK):
        raise SystemExit(f"선택 잠금 파일이 없습니다: {rel} (선택을 잠그기 전에는 test를 열지 않는다)")
    try:
        subprocess.run(["git", "-C", REPO, "ls-files", "--error-unmatch", rel], check=True, capture_output=True)
        dirty = subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", rel]).returncode
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise SystemExit(f"{rel}이 git에 커밋돼 있지 않습니다")
    if dirty:
        raise SystemExit(f"{rel}이 커밋된 뒤 고쳐졌습니다")
    lock = read_json(LOCK)
    if lock.get("schema") != "rare_rotation_final_selection_lock" or not lock.get("decision"):
        raise SystemExit(f"{rel} 형식이 다릅니다")
    return lock, sha256_file(LOCK)


def rare_metrics(met, rc):
    others = [c for c in range(len(met["per_class_recall"])) if c != rc]
    return dict(rare_recall=float(met["per_class_recall"][rc]), rare_f1=float(met["per_class_f1"][rc]),
                rare_precision=float(met["per_class_precision"][rc]),
                non_rare_macro_f1=float(np.mean([met["per_class_f1"][c] for c in others])),
                non_rare_recall=float(np.mean([met["per_class_recall"][c] for c in others])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--split", default=os.path.join(HERE, "ext_split.json"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--artifacts-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    lock, lock_sha = check_lock()
    print(f"[lock] {os.path.relpath(LOCK, REPO)} sha256 {lock_sha[:12]} | 최종: {lock['decision']}", flush=True)
    paths = sorted({q for g in a.runs for q in glob.glob(g)})
    m = V2Manifests(a.manifests)
    sp = read_json(a.split)
    if sp["data_version"] != m.data_version or sp["test_eval_hash"] != m.eval_hash("test"):
        raise SystemExit("ext_split.json이 지금 manifest와 다릅니다")
    if sha256_json(sp["ext_test"]) != sp["ext_test_hash"] or set(sp["ext_val"]) & set(sp["ext_test"]):
        raise SystemExit("ext_split.json 손상 또는 val/test 겹침")
    test_ids = m.eval_ids("test")
    allowed = set(sp["ext_test"])
    ext_test_ids = [i for i in test_ids if m.by_id[i]["source_index"] in allowed]
    assert len(ext_test_ids) == len(allowed)
    sets = {"ext_test": EvalImages(m, ext_test_ids), "test_full": EvalImages(m, test_ids)}
    store = ImageStore(m, a.pool_root)
    arr, _ = build_cache(store, test_ids, a.cache_root, m.meta["image_shape"])
    pos = {i: k for k, i in enumerate(test_ids)}
    sets["test_full"].attach(arr)
    sets["ext_test"].attach(np.asarray(arr)[[pos[i] for i in ext_test_ids]])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(a.out, "OPENED"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "logits"), exist_ok=True)
    rows = []
    for path in paths:
        rec = read_json(path)
        if rec.get("schema") != 2 or rec.get("status") not in ("trained", "evaluated"):
            print(f"[skip] {path}: status {rec.get('status')}", flush=True)
            continue
        if not rec["cond"].endswith("_0050") or rec["data"]["subset_id"] != "r101":
            print(f"[skip] {rec['run_id']}: 희소 클래스 돌리기 조건(*_0050, r101)이 아님", flush=True)
            continue
        marker = os.path.join(a.out, "OPENED", rec["run_id"])
        if os.path.exists(marker):
            print(f"[skip] {rec['run_id']}: 이미 test를 연 run (다시 열지 않음)", flush=True)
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
        with open(marker, "w") as f:  # 지표를 보기 전에 '열었음'을 먼저 남긴다
            f.write(datetime.datetime.now().isoformat(timespec="seconds"))
        rc = rare_class(rec["cond"])
        out = dict(run_id=rec["run_id"], method=rec["method"], protocol_id=pid, seed=rec["seed"], cond=rec["cond"],
                   rare_class=CLASS_NAMES[rc], checkpoint="last", lock_sha256=lock_sha,
                   opened_at=datetime.datetime.now().isoformat(timespec="seconds"))
        zs = {}
        for name, ev in sets.items():
            z = predict(model, ev, mean, std, device, amp, int(protocol["eval_batch_size"]))
            met = compute_metrics(z, ev.labels, sample_ids=ev.ids)
            met = dict(met, **rare_metrics(met, rc))
            out[name] = {k: float(met[k]) for k in KEYS}
            zs[name], zs[name + "__labels"] = z.astype(np.float32), np.asarray(ev.labels, dtype=np.int16)
            rows.append(dict(run_id=rec["run_id"], method=rec["method"], protocol=pid, seed=rec["seed"], cond=rec["cond"],
                             rare_class=CLASS_NAMES[rc], split=name, **out[name]))
        with open(os.path.join(a.out, rec["run_id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        np.savez_compressed(os.path.join(a.out, "logits", rec["run_id"] + ".npz"), **zs)
        print(f"[ok] {rec['run_id']}", flush=True)
    if rows:
        with open(os.path.join(a.out, f"per_run_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["run_id", "method", "protocol", "seed", "cond", "rare_class", "split"] + KEYS)
            w.writeheader()
            w.writerows(rows)
    print(f"[done] {len(rows) // 2} run 평가", flush=True)


if __name__ == "__main__":
    main()
