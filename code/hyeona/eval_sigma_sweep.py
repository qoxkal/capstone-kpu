"""평가 색 변화 강도(HED sigma)를 바꿔 가며 학습이 끝난 v2 run의 last.pt를 다시 잰다. 재학습 없음. (팀 합의 전 제안 실험)

  - 평가 자료: val_select(원래 val 6,000장)만. 추가 val(ext_val)과 최종 test는 읽지 않는다.
  - 평가 강도 sigma 기본 0, 0.05, 0.10, 0.20. sigma=0은 변환 없이 원래 입력(predict), 나머지는 bias=0, p=1의 HED 변환.
  - 변환 방향은 사진마다 고정이다. sample_stain은 alpha = 1 + sigma*(2u-1) 이고 u는 고정 시드(기본 20261106)에서 뽑으므로
    같은 시드로 sigma만 바꾸면 u가 같아 변화 방향은 같고 크기만 달라진다. sigma=0.20은 eval_extval.py의 색 변화 val과 같은 변환이다.
  - eval_extval.py는 고치지 않고 그 함수(predict_shifted, non_tum_recall 등)를 가져다 쓴다.
  - 결과는 run.json을 고치지 않고 --out 폴더에만 쓴다: run별 JSON, per_run_sigma.csv, logits/<run_id>.npz (서버 /data/$USER/... 에 둘 것, npz는 저장소에 올리지 않는다).
  - --reference-csv 에 기존 eval_extval.py의 per_run.csv를 주면 sigma=0 결과가 val_select와, sigma=0.20 결과가 val_select_cs와 같은지 비교해 출력한다.
GPU 노드의 job 안에서만 실행한다 (master 노드 금지). 사용 예는 sigma_sweep.sbatch.
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))
sys.path.insert(0, os.path.join(REPO, "code", "bomin", "ext_val"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_extval as E  # noqa: E402  (보민의 평가 코드: 수정하지 않고 함수만 사용)
from v2.augment import sample_stain  # noqa: E402
from v2.config import load_protocol  # noqa: E402
from v2.data import EvalImages, ImageStore, build_cache  # noqa: E402
from v2.ids import read_json, sha256_file  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402
from v2.metrics import compute_metrics  # noqa: E402
from v2.model import build_model  # noqa: E402
from v2.train import predict  # noqa: E402

SHOW = ("tum_recall", "tum_precision", "macro_f1")


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run.json glob (따옴표 필수)")
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--artifacts-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.20])
    p.add_argument("--bias", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=20261106, help="변형 시드 (모든 run, 모든 sigma에 같은 시드)")
    p.add_argument("--expect-runs", type=int, default=None, help="평가할 run 수가 이 값과 다르면 중단")
    p.add_argument("--reference-csv", nargs="*", default=[], help="eval_extval.py의 per_run.csv (재현 확인용)")
    return p.parse_args()


def check_reference(rows, ref_files):
    ref = {}
    for fn in ref_files:
        for r in csv.DictReader(open(fn, encoding="utf-8")):
            ref[(r["run_id"], r["split"])] = r
    pairs = (("0.00", "val_select"), ("0.20", "val_select_cs"))
    for sg, split in pairs:
        diffs, n = [], 0
        for r in rows:
            if f"{r['sigma']:.2f}" != sg:
                continue
            q = ref.get((r["run_id"], split))
            if q is None:
                continue
            n += 1
            diffs += [abs(float(q[k]) - r[k]) for k in SHOW]
        if n:
            print(f"[재현 확인] sigma={sg} vs 기존 {split}: run {n}개, 지표 최대 차이 {max(diffs):.6f}", flush=True)
        else:
            print(f"[재현 확인] sigma={sg} vs 기존 {split}: 비교할 기존 결과 없음", flush=True)


def main():
    a = get_args()
    paths = sorted({p for g in a.runs for p in glob.glob(g)})
    if a.expect_runs is not None and len(paths) != a.expect_runs:
        raise SystemExit(f"run.json이 {len(paths)}개입니다 (기대 {a.expect_runs}개). --runs 패턴을 확인하세요")
    m = V2Manifests(a.manifests)
    ev = EvalImages(m, m.eval_ids("val", "val_select"))
    store = ImageStore(m, a.pool_root)
    arr, _ = build_cache(store, ev.ids, a.cache_root, m.meta["image_shape"])
    ev.attach(arr)
    shifts = {s: sample_stain(np.random.default_rng(a.seed), len(ev.ids), s, a.bias, 1.0) for s in a.sigmas if s > 0}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for path in paths:
        rec = read_json(path)
        if rec.get("schema") != 2 or rec.get("status") not in ("trained", "evaluated"):
            print(f"[skip] {path}: status {rec.get('status')}", flush=True)
            continue
        d = rec["data"]
        if (m.data_version, m.pool_hash, m.val_roles_hash) != (d["data_version"], d["pool_manifest_hash"], d["val_roles_hash"]):
            raise SystemExit(f"{path}: manifest가 학습 때와 다름")
        pid = rec["protocol"]["protocol_id"]
        protocol, phash = load_protocol(os.path.join(REPO, E.PROTOCOL_FILES[pid]))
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
        bs = int(protocol["eval_batch_size"])
        out = dict(run_id=rec["run_id"], method=rec["method"], protocol_id=pid, seed=rec["seed"], checkpoint="last",
                   checkpoint_update=ck.get("update"), eval_set="val_select",
                   color_shift=dict(sigmas=a.sigmas, bias=a.bias, seed=a.seed, p=1.0))
        zs = {"labels": np.asarray(ev.labels, dtype=np.int16)}
        for s in a.sigmas:
            z = predict(model, ev, mean, std, device, amp, bs) if s == 0 else E.predict_shifted(model, ev, shifts[s], mean, std, device, amp, bs)
            met = dict(compute_metrics(z, ev.labels, sample_ids=ev.ids))
            met["non_tum_recall"] = E.non_tum_recall(met)
            out[f"sigma_{s:.2f}"] = {k: float(met[k]) for k in E.KEYS}
            zs[f"sigma_{s:.2f}"] = z.astype(np.float32)
            rows.append(dict(run_id=rec["run_id"], method=rec["method"], protocol=pid, seed=rec["seed"], sigma=s,
                             **out[f"sigma_{s:.2f}"]))
        with open(os.path.join(a.out, rec["run_id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        os.makedirs(os.path.join(a.out, "logits"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "logits", rec["run_id"] + ".npz"), **zs)
        print("[ok] " + rec["run_id"] + ": " + " | ".join(f"σ={s:.2f} TUM recall {out[f'sigma_{s:.2f}']['tum_recall']:.4f}" for s in a.sigmas), flush=True)
    with open(os.path.join(a.out, "per_run_sigma.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "method", "protocol", "seed", "sigma"] + E.KEYS)
        w.writeheader()
        w.writerows(rows)
    if a.reference_csv:
        check_reference(rows, a.reference_csv)
    g = defaultdict(list)
    for r in rows:
        g[(r["method"], r["protocol"], r["sigma"])].append(r)
    print(f"\n{'method':<8} {'protocol':<17} {'sigma':>5}  n  TUM recall      TUM precision   macro-F1")
    for k in sorted(g):
        def ms(key):
            x = [r[key] * 100 for r in g[k]]
            return f"{statistics.mean(x):6.2f}±{(statistics.stdev(x) if len(x) > 1 else 0):4.2f}"
        print(f"{k[0]:<8} {k[1]:<17} {k[2]:5.2f} {len(g[k]):2d}  " + "  ".join(ms(x) for x in SHOW))
    print(f"\n[sigma_sweep] 끝: {os.path.join(a.out, 'per_run_sigma.csv')}", flush=True)


if __name__ == "__main__":
    main()
